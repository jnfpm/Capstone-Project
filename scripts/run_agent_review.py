"""Run a mediated prosecution/defense review for one AML model alert.

From the repository root:
    python scripts/run_agent_review.py --list-alerts
    python scripts/run_agent_review.py --row-id 123456
    python scripts/run_agent_review.py --row-id 123456 --no-mediate

The first command lists eligible alerts from the saved test alerts. The second
re-scores that alert with the saved bundle, retrieves its source transactions,
and generates two independent reports. Defense replies first, then Prosecution
responds. Defense replies again only if points remain open. The mediator
assesses the case only when the debate finishes without errors.
Use --no-mediate to request only the two independent reviews.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Make the repository root importable when this file is run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELLING_ROOT = PROJECT_ROOT / "modelling"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ALERTS_PATH = MODELLING_ROOT / "runtime_data" / "alerts.parquet"  # test alerts, without labels


def list_alerts(limit: int) -> None:
    """Print model-generated test alerts without showing their ground-truth labels."""
    if not ALERTS_PATH.is_file():
        raise FileNotFoundError(
            f"Saved test alerts are missing: {ALERTS_PATH}. Run scripts/export_runtime_data.py."
        )

    alerts = pd.read_parquet(ALERTS_PATH, columns=["row_id", "Timestamp", "score"])
    alerts = alerts.sort_values(["Timestamp", "score"], ascending=[True, False]).head(limit)

    if alerts.empty:
        print("No model alerts were found in the saved test scores.")
        return

    print("Model alerts you can review (copy a row_id for the next command):")
    print(alerts.to_string(index=False))


def print_report(title: str, report: object) -> None:
    """Print one agent's findings and their evidence IDs in a readable form."""
    print(f"\n{title}")
    for number, finding in enumerate(report.findings, start=1):
        print(f"{number}. {finding.claim}")
        print(f"   Evidence: {', '.join(finding.evidence_ids)}")


def review(row_id: int, *, mediate: bool = True) -> None:
    """Score one row and pass its supported case evidence to the reviewers."""
    # Import here so --help and --list-alerts do not need the provider SDKs.
    from clear import tracing
    from clear.service import review_alert
    from clear.store import make_store

    workflow = "mediated review" if mediate else "independent reviews"
    print(
        f"Preparing alert {row_id}; requesting {workflow}...",
        flush=True,
    )
    # Like the app, send one Langfuse trace per review when the keys are set.
    # A failed step then shows where it stopped and the type of error.
    tracing.enable()
    try:
        with tracing.request_trace(
            "agent-review", session_id=None, input={"row_id": row_id, "mediate": mediate}
        ) as trace:
            result = review_alert(row_id, store=make_store(), mediate=mediate)
            trace.update(metadata={
                "stop_reason": result.debate.stop_reason,
                "failed_stage": result.debate.failed_stage,
                "mediated": result.mediation is not None,
            })
    finally:
        tracing.flush()
    if trace.trace_id:
        print(f"Langfuse trace: {trace.trace_id}")
    print(f"Alert {result.alert_id} | model score: {result.score:.6f}")
    if result.reasons:
        print("Model explanation (signals, not proof):")
        for reason in result.reasons:
            print(f"- {reason}")

    print_report("PROSECUTION REVIEW", result.debate.prosecution)
    print_report("DEFENSE REVIEW", result.debate.defense)
    debate = result.debate
    for label, turn in (
        ("DEFENSE REPLY", result.defense_reply),
        ("PROSECUTION REBUTTAL", debate.prosecution_rebuttal),
        ("FINAL DEFENSE RESPONSE", debate.defense_response),
    ):
        if turn:
            print(f"\n{label}")
            for reply in turn.replies:
                print(f"{reply.prosecution_finding}. {reply.position}: {reply.claim}")
                print(f"   Evidence: {', '.join(reply.evidence_ids)}")
    if debate.stop_reason:
        print(f"\nRounds completed: {debate.rounds_completed} | Stop: {debate.stop_reason}")
    if debate.failed_stage == "mediator":
        raise SystemExit("The mediator failed twice. The debate above is kept, with no assessment.")
    if debate.failed_stage:
        raise SystemExit(f"Incomplete debate at {debate.failed_stage}. Mediation skipped.")
    if result.mediation is not None:
        print("\nMEDIATOR ASSESSMENT")
        for finding in result.mediation.findings:
            print(
                f"{finding.prosecution_finding}. {finding.outcome}: "
                f"{finding.assessment}"
            )
            if finding.debate:
                print(f"   {finding.debate}")
            print(f"   Evidence: {', '.join(finding.evidence_ids)}")
            for question in finding.open_questions:
                print(f"   Open question: {question}")
        if result.mediation.open_questions:
            print("\nOPEN QUESTIONS FOR THE CASE")
            for question in result.mediation.open_questions:
                print(f"- {question}")
        print(f"\nMEDIATOR SUMMARY\n{result.mediation.summary}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select an AML model alert and send its evidence for two-sided review "
            "and mediation."
        )
    )
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--list-alerts",
        action="store_true",
        help="list saved test alerts; does not call an external language model",
    )
    choice.add_argument(
        "--row-id",
        type=int,
        help="review this prepared transaction row (up to 24 API calls by default)",
    )
    parser.add_argument(
        "--no-mediate",
        dest="mediate",
        action="store_false",
        help="skip the debate and mediator; run only the independent reviews",
    )
    parser.set_defaults(mediate=True)
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="maximum number of alerts shown with --list-alerts (default: 10)",
    )
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.list_alerts:
        list_alerts(args.limit)
    else:
        review(args.row_id, mediate=args.mediate)


if __name__ == "__main__":
    main()
