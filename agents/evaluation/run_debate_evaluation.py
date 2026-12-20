"""Prepare one debate for manual Langfuse review. Only --live calls the model.

Examples from the project root:
    python agents/evaluation/run_debate_evaluation.py --case 01
    python agents/evaluation/run_debate_evaluation.py --ibm-validation 3254461
    python agents/evaluation/run_debate_evaluation.py --ibm-validation 3254461 --from-run 20261219-204159

Add --live to either prepare fresh reports or debate the selected saved reports.
"""

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agents import config, orchestrator, tracing
from agents.contracts import AgentReport, Evidence, Finding, validate_report
from agents.evaluation.run_evaluation import CASES, RESULTS, VALIDATION, prepare_ibm
from agents.investigation_tools import Investigation, merge_evidence
from agents.reference_cases import build_reference_context


def saved_reports(case, context, run_id):
    """Rebuild the shared case without letting either report borrow the other's citations."""
    path = RESULTS / run_id / "details.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for row in run["reviews"] if row["case"] == case]
    if len(rows) != 2 or {row["agent"] for row in rows} != {"prosecution", "defense"}:
        raise ValueError(f"Expected one report per agent for {case} in {path}.")

    initial_ids = [item.id for item in Investigation(context).seen]
    reports = {}
    seen = {}
    for row in rows:
        role = row["agent"]
        report = row.get("report")
        if row.get("failure") or not report or report["agent"] != role:
            raise ValueError(f"Missing or invalid {role} report.")
        if row["initial_ids"] != initial_ids:
            raise ValueError(f"The starting evidence for {role} has changed.")
        seen[role] = tuple(Evidence(**item) for item in row["evidence"])
        if not set(initial_ids).issubset(item.id for item in seen[role]):
            raise ValueError(f"Incomplete starting evidence for {role}.")
        reports[role] = AgentReport(role, [Finding(**item) for item in report["findings"]])
        validate_report(reports[role], seen[role])

    # Saved reports contain only what each agent saw. Include the full base case too.
    # Reject conflicting IDs rather than silently replacing a saved fact.
    facts = merge_evidence(context.evidence, seen["prosecution"], seen["defense"])
    return orchestrator.DebateResult(
        reports["prosecution"], reports["defense"], replace(context, evidence=facts)
    )


def evaluate(case, context, initial, run_id):
    """Use the real debate and its existing per-turn traces. Never call the Mediator."""
    name = f"debate-evaluation-{case}"
    session = datetime.now(timezone.utc).strftime("debate-%Y%m%d-%H%M%S-%f")
    print("Langfuse trace:", name, "| Session:", session, flush=True)
    # In replay mode, supply the saved reports only for this single CLI run.
    # The orchestrator still builds, calls and validates each debate turn normally.
    source = patch.object(orchestrator, "review_case", return_value=initial) if initial else nullcontext()
    try:
        with tracing.request_trace(name, session_id=session, input={"case": case}) as trace:
            trace.update(metadata={"model": config.MODEL, "provider": config.PROVIDER,
                                   "report_source": run_id or "fresh"})
            with source:
                result = orchestrator.run_debate(context)
            # Keep original evidence IDs available for manual citation checks.
            trace.update(
                output={"prosecution": asdict(result.prosecution), "defense": asdict(result.defense),
                        "evidence": [asdict(item) for item in result.context.evidence]},
                metadata={"rounds_completed": result.rounds_completed,
                          "stop_reason": result.stop_reason, "failed_stage": result.failed_stage},
            )
            print("Rounds completed:", result.rounds_completed, "| Stop:", result.stop_reason)
            if result.stop_reason == "error":
                trace.update(level="ERROR", status_message=result.failed_stage)
                print("Incomplete debate at", result.failed_stage)
                return 1
            return 0
    finally:
        tracing.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", choices=CASES, help="Fictional reference case.")
    group.add_argument("--ibm-validation", type=int, choices=VALIDATION, help="One validation alert.")
    parser.add_argument("--from-run", help="Reuse reports from a results folder (YYYYMMDD-HHMMSS).")
    parser.add_argument("--live", action="store_true", help="Run the model and trace the debate in Langfuse.")
    args = parser.parse_args()

    try:
        if args.from_run is not None:
            datetime.strptime(args.from_run, "%Y%m%d-%H%M%S")
        if args.case:
            case = CASES[args.case]
            context = build_reference_context(case)
        else:
            case = f"ibm-val-{args.ibm_validation}"
            context = prepare_ibm(args.ibm_validation, "val")
        initial = saved_reports(case, context, args.from_run) if args.from_run else None
    except (OSError, ValueError, LookupError, TypeError) as error:
        parser.error(str(error))

    print(case, "| Reports:", args.from_run or "fresh investigations", flush=True)
    if not args.live:
        print("Inputs ready. No model calls or traces sent.")
        return 0
    if not config.API_KEY:
        parser.error(f"Missing {config.KEY_NAME}.")
    if not tracing.enable():
        parser.error("Langfuse keys are required for manual debate evaluation.")
    if not config.TRACE_CONTENT:
        print("TRACE_CONTENT=false hides the arguments and citations in Langfuse.")
    return evaluate(case, context, initial, args.from_run)


if __name__ == "__main__":
    raise SystemExit(main())
