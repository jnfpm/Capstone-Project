"""Evaluate fictional cases or selected IBM alerts. Paid calls require --live."""

import argparse
import json
import subprocess
import sys
import unittest
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from clear import config, service, tracing
from clear.agents import defense, prosecution
from clear.contracts import validate_report
from clear.tools.investigation_tools import Investigation
from clear.reference_cases import CASE_NAMES, build_reference_context
from clear.store import make_store

CASES = {name[:2]: name for name in CASE_NAMES}
# Keep only row IDs here. The expected answers belong to the reviewers.
VALIDATION = (3391195, 3654766, 3519372, 3531262, 3271585, 3724563, 3674389, 3254461)
FINAL_TEST = (4208632, 4831090)
RESULTS = Path(__file__).parent / "results"


def prepare_ibm(row_id, split):
    """Verify the split and let the existing pipeline build the agent input."""
    actual, _ = service._find_alert(row_id, service.DEFAULT_FEATURES_DIR)
    if actual != split:
        raise ValueError(f"{row_id} belongs to {actual}, expected {split}.")
    context = service.build_alert_case(row_id, store=make_store()).context
    # Missing source data would make an empty history look like a model decision.
    if context.older_history is None:
        raise ValueError(f"History source unavailable for IBM alert {row_id}.")
    return context


def check_empty_case():
    """Reuse the two offline tests. Case 05 never enters the live case list."""
    prefix = "clear.tests.test_orchestrator.ReviewCaseTests.test_case_05_"
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        prefix + "empty_evidence_stops_before_model_and_defense",
        prefix + "each_role_rejects_empty_evidence_directly",
    ])
    return unittest.TextTestRunner().run(suite).wasSuccessful()


@contextmanager
def collect_steps(steps):
    """Listen to the existing trace events during one sequential evaluation."""
    original = tracing.observation

    @contextmanager
    def observe(name, *, as_type="span", **attributes):
        with original(name, as_type=as_type, **attributes) as span:
            if as_type not in ("generation", "tool"):
                yield span
                return
            step = {"type": as_type, "name": name}
            steps.append(step)
            if as_type == "tool":
                step["arguments"] = tracing.to_jsonable(attributes.get("input"))

            # Keep the metrics and tool results, without duplicating full prompts.
            class Recorder:
                def update(self, **data):
                    span.update(**data)
                    if as_type == "generation":
                        step.update(data.get("usage_details") or {})
                        step["cache_requested"] = data.get("metadata", {}).get("cache_requested", False)
                    else:
                        result = data.get("output") or {}
                        step["ids"] = []
                        if "error" in result:
                            step["error"] = result["error"]

            yield Recorder()

    # Only the observer changes. The model and tools run normally.
    with patch.object(tracing, "observation", observe):
        yield


def usage_summary(calls):
    """Keep total input comparable with earlier runs, including re-used tokens."""
    def total(key):
        counts = []
        for call in calls:
            # Draft and revision requests have no cache instruction.
            if key.startswith("cache_") and not call.get("cache_requested"):
                counts.append(call.get(key, 0))
            elif key in call:
                counts.append(call[key])
            else:
                return None
        return sum(counts) if counts else None

    regular = total("input")
    written = total("cache_creation_input_tokens")
    reused = total("cache_read_input_tokens")
    output = total("output")
    usage = {"regular_input": regular, "cache_write": written, "cache_read": reused,
             "input": None, "output": output}
    if None in (regular, written, reused):
        return usage
    usage["input"] = regular + written + reused

    # Standard Claude Opus 5.5 prices in USD per million tokens, 5-minute writes.
    # Compare identical calls at normal prices. Negative savings mean extra cost.
    # https://platform.claude.com/docs/en/build-with-claude/prompt-caching
    if config.PROVIDER == "anthropic" and config.MODEL == "claude-opus-5-5" and output is not None:
        normal = (usage["input"] * 4 + output * 20) / 1_000_000
        cost = (regular * 4 + written * 5 + reused * 0.20 + output * 20) / 1_000_000
        usage.update(estimated_usd=round(cost, 7), without_cache_usd=round(normal, 7),
                     savings_usd=round(normal - cost, 7))
    return usage


def evaluate(context, role):
    investigation = Investigation(context)
    steps = []
    row = {"agent": role, "initial_ids": [e.id for e in investigation.seen], "steps": steps}
    create = {"prosecution": prosecution.create_report, "defense": defense.create_report}[role]
    start = perf_counter()
    try:
        with collect_steps(steps):
            report = create(context, investigation=investigation)
        validate_report(report, investigation.seen)
        row["report"] = asdict(report)
    except Exception as error:
        # A failed run still counts. Never save raw provider errors or credentials.
        row["failure"] = type(error).__name__
    row["seconds"] = round(perf_counter() - start, 2)
    # Tool responses now use short labels. Save the original IDs in the audit log.
    successful = (s for s in steps if s["type"] == "tool" and "error" not in s)
    for step, lookup in zip(successful, investigation.calls):
        step["ids"] = lookup["ids"]
    row["evidence"] = [asdict(e) for e in investigation.seen]
    calls = [s for s in steps if s["type"] == "generation"]
    tools = [s for s in steps if s["type"] == "tool"]
    row["calls"] = len(calls)
    row["repeats"] = len(tools) - len({
        (s["name"], json.dumps(s["arguments"], sort_keys=True)) for s in tools
    })
    row.update(usage_summary(calls))
    return row


def summary(run):
    lines = [f"# {run['dataset']}", "", f"{run['model']} · {run['started']} · {run['commit']}",
             "", f"Investigation caching requested: {run['prompt_caching']}",
             "", "Case 05 passed offline. Report quality requires human review."]
    for row in run["reviews"]:
        tools = [s["name"] + (" (error)" if "error" in s else "")
                 for s in row["steps"] if s["type"] == "tool"]
        lines += ["", f"## {row['case']} — {row['agent']}", "",
                  f"- Tools in order: {', '.join(tools) or 'none'}",
                  f"- Repeated requests: {row['repeats']}",
                  f"- Model calls: {row['calls']} · {row['seconds']} seconds",
                  f"- Total input / output tokens: {row['input']} / {row['output']}"]
        if run["provider"] == "anthropic":
            lines.append(f"- Regular input / cache writes / cache reads: "
                         f"{row.get('regular_input')} / {row.get('cache_write')} / {row.get('cache_read')}")
        if "estimated_usd" in row:
            lines.append(f"- Estimated USD: {row['estimated_usd']:.5f} vs "
                         f"{row['without_cache_usd']:.5f} without caching "
                         f"(estimated savings: {row['savings_usd']:+.5f})")
        lines.append("")
        if "failure" in row:
            lines.append(f"Failed: {row['failure']}")
            continue
        for finding in row["report"]["findings"]:
            lines += [finding["claim"], "", "Evidence: " + ", ".join(finding["evidence_ids"]), ""]
    return "\n".join(lines)


def evaluate_case(case, context, run, folder):
    """Keep both independent reports under one trace for this case."""
    session = f"evaluation-{folder.name}"
    reports = {}
    try:
        with tracing.request_trace(
            f"evaluation-{case}", session_id=session, input={"case": case}
        ) as trace:
            trace.update(metadata={"commit": run["commit"], "model": run["model"],
                                   "prompt_caching": run["prompt_caching"]})
            for role in ("prosecution", "defense"):
                print(case, role, flush=True)
                # The agent's tool calls, draft and revision appear under its name.
                with tracing.observation(f"{role} report") as span:
                    row = evaluate(context, role)
                    # Attach the estimate to the role, without billing its calls twice.
                    if "estimated_usd" in row:
                        span.update(metadata={k: v for k, v in row.items() if k.endswith("_usd")})
                    if "failure" in row:
                        span.update(level="ERROR", status_message=row["failure"])
                    else:
                        # The final report uses the original evidence IDs.
                        reports[role] = row["report"]
                        span.update(output=row["report"])

                run["reviews"].append({"case": case, **row})
                (folder / "details.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
                (folder / "report.md").write_text(summary(run), encoding="utf-8")
                if "failure" in row:
                    trace.update(level="ERROR", status_message=f"{role}: {row['failure']}",
                                 output={"status": "failed", "agent": role})
                    print("Stopped:", row["failure"])
                    return False
                print(row["calls"], "calls, tokens in/out:", row["input"], row["output"], flush=True)
            trace.update(output={"status": "completed", "reports": reports})
            return True
    finally:
        # Send the trace after it closes, even if an agent failed.
        tracing.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-langfuse", action="store_true",
                        help="Send one diagnostic trace without loading a case or calling the LLM.")
    parser.add_argument("--live", action="store_true", help="Allow paid model calls.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cases", nargs="+", choices=CASES, help="Fictional cases, e.g. 01 04.")
    group.add_argument("--ibm-validation", nargs="+", type=int, choices=VALIDATION,
                       help="Validation IDs. Without --live, check the inputs offline.")
    group.add_argument("--ibm-test", nargs="+", type=int, choices=FINAL_TEST,
                       help="Reserved IDs for the final evaluation only.")
    args = parser.parse_args()
    ids = args.ibm_validation or args.ibm_test
    selected = ids or args.cases or []
    if args.check_langfuse:
        if args.live or selected:
            parser.error("Use --check-langfuse on its own.")
        if not tracing.enable():
            parser.error("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in the root .env.")
        # A local flush alone cannot confirm that the server received the trace.
        name = "clear-check-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        with tracing.request_trace(name, session_id=None, input="Connection check") as trace:
            trace.update(output="No model calls")
        tracing.flush()
        print("Confirm receipt in the team's Langfuse project by searching for", name)
        return 0
    if args.live and not selected:
        parser.error("Choose fictional cases or IBM IDs for a live run.")
    if args.cases and not args.live:
        parser.error("Fictional reports require --live.")
    if len(set(selected)) != len(selected):
        parser.error("Select each case only once.")
    if not check_empty_case():
        return 1
    print("05 passed offline.", flush=True)
    # Check every selected alert before spending tokens on the first one.
    cases = {}
    dataset = "Fictional cases"
    if ids:
        split = "val" if args.ibm_validation else "test"
        dataset = "IBM validation" if split == "val" else "IBM final test"
        for row_id in ids:
            context = prepare_ibm(row_id, split)
            cases[f"ibm-{split}-{row_id}"] = context
            print(dataset, row_id, "ready.", flush=True)
    elif args.cases:
        cases = {CASES[n]: build_reference_context(CASES[n]) for n in args.cases}
    if not args.live:
        return 0
    if not config.API_KEY:
        parser.error(f"Missing {config.KEY_NAME}.")

    # Case 05 stays offline. Live cases use the same tracing setup as Streamlit.
    if tracing.enable():
        print("Langfuse tracing enabled.")
    else:
        print("Langfuse keys missing. Saving local results only.")

    now = datetime.now(timezone.utc)
    folder = RESULTS / now.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run = {"dataset": dataset, "started": now.isoformat(), "commit": commit, "provider": config.PROVIDER,
           "prompt_caching": config.PROVIDER == "anthropic" and config.PROMPT_CACHING,
           "model": config.MODEL, "05": "passed offline", "reviews": []}
    print(folder, flush=True)
    for case, context in cases.items():
        if not evaluate_case(case, context, run, folder):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
