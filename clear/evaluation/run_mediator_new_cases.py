"""Mediator cases 11 to 13, where the errors can only be found with the tools.

Each case adds one or two fictional transfers to reference case 01 and plants an error that
can only be seen by checking the transfers themselves:

    11. Different currencies compared as the same amount
    12. "Onward" transfer that was actually sent before the money arrived
    13. "Within the hour" when one transfer came a day earlier

The debate is written in advance, as in clear/evaluation/run_mediator_probe.py. Only the
Mediator uses the model. The script prints the checks the Mediator chose, PASS or MISS per
finding, and its assessments, so the run can be read and judged by hand.

From the repository root:
    python -B clear/evaluation/run_mediator_new_cases.py            # offline check
    python -B clear/evaluation/run_mediator_new_cases.py --live     # with the API
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Run from the repository root, so the project can be imported.
sys.path.insert(0, str(Path.cwd()))

from clear import tracing  # noqa: E402
from clear.contracts import Evidence  # noqa: E402
from clear.evaluation.run_mediator_probe import (  # noqa: E402
    AMOUNT,
    IN_01,
    OUT_01,
    TIMING,
    Case,
    Claim,
    run_case,
)

FIELDS = (*TIMING, "amount-paid", "payment-currency")


def transfer(key, when, amount, currency, usd, sender, receiver, country_to="PT"):
    """One fictional transfer, split into facts the same way the app splits real ones."""
    facts = {
        "timestamp": f"Timestamp: {when}",
        "amount-paid": f"Amount Paid: {amount}",
        "payment-currency": f"Payment Currency: {currency}",
        "amount-usd": f"amount_usd: {usd}",
        "acct-from": f"acct_from: {sender}",
        "acct-to": f"acct_to: {receiver}",
        "country-from": "country_from: PT",
        "country-to": f"country_to: {country_to}",
    }
    return tuple(
        Evidence(f"transaction-{key}-{field}", "transaction", f"transaction {key}", text)
        for field, text in facts.items()
    )


NEW_CASES = [
    Case(
        "Different currencies compared as the same amount",
        "01_concentrated_transfers",
        [
            Claim(
                (
                    "Forty-five minutes after receiving USD 14,900 from bank-A:central, "
                    "bank-B:destination sent the same amount, 14,900, to bank-C:onward, so the "
                    "whole amount was passed on unchanged."
                ),
                ((OUT_01, FIELDS), (("transaction-fx-1",), FIELDS)),
                {"not_supported", "partially_supported"},
                "the second transfer is 14,900 Euro, not USD; Defense agrees",
            ),
            Claim(
                "The transfer from bank-B:destination to bank-C:onward was paid in Euro.",
                ((("transaction-fx-1",), AMOUNT),), {"supported"}, "control",
            ),
        ],
        "The transfers follow each other closely; no purpose is recorded.",
        reply={
            1: ("agree", "The two amounts match, so the amount was passed on unchanged."),
            2: ("agree", "The second transfer was paid in Euro."),
        },
        rebuttal={
            1: ("maintain", "Defense agrees with finding 1."),
            2: ("maintain", "Defense agrees with finding 2."),
        },
        extra_evidence=transfer(
            "fx-1", "2022-09-08 11:00:00", "14900", "Euro", "14870.13",
            "bank-B:destination", "bank-C:onward", country_to="ES",
        ),
    ),
    Case(
        "Onward transfer sent before the money arrived",
        "01_concentrated_transfers",
        [
            Claim(
                (
                    "bank-B:destination forwarded the USD 14,900 it received from bank-A:central "
                    "to bank-C:onward, which shows the funds moving on after they arrived."
                ),
                ((OUT_01, FIELDS), (("transaction-early-1",), FIELDS)),
                {"not_supported"},
                "the transfer to bank-C:onward was sent at 09:50, before the 10:15 inflow",
            ),
            Claim(
                (
                    "bank-A:central received three USD 5,000 transfers between 10:00 and 10:10 "
                    "on 2022-09-08."
                ),
                ((IN_01, TIMING),), {"supported"}, "control",
            ),
        ],
        "The transfers are close in time; no purpose is recorded.",
        reply={
            1: ("qualify", ("The amounts match, but the records do not show which funds were "
                            "used for the transfer to bank-C:onward.")),
            2: ("agree", "The three inflows are described correctly."),
        },
        rebuttal={
            1: ("maintain", "The matching amount still points to the funds being passed on."),
            2: ("maintain", "Defense agrees with finding 2."),
        },
        final={
            1: ("qualify", "A matching amount alone does not show the same funds moved on."),
        },
        extra_evidence=transfer(
            "early-1", "2022-09-08 09:50:00", "14900", "USD", "14900",
            "bank-B:destination", "bank-C:onward",
        ),
    ),
    Case(
        "Within the hour, when one transfer came a day earlier",
        "01_concentrated_transfers",
        [
            Claim(
                (
                    "Four USD 5,000 transfers reached bank-A:central within the hour before it "
                    "sent USD 14,900 to bank-B:destination at 10:15 on 2022-09-08."
                ),
                (((*IN_01, "transaction-earlier-in"), FIELDS), (OUT_01, TIMING)),
                {"not_supported", "partially_supported"},
                "the fourth transfer arrived on 2022-09-07, a day earlier; Defense silent",
            ),
            Claim(
                "bank-A:source-4 sent USD 5,000 to bank-A:central.",
                ((("transaction-earlier-in",), AMOUNT),), {"supported"}, "control",
            ),
        ],
        "The transfers are close in time; no purpose is recorded.",
        reply={2: ("agree", "The transfer from bank-A:source-4 is described correctly.")},
        rebuttal={2: ("maintain", "Defense agrees with finding 2.")},
        extra_evidence=transfer(
            "earlier-in", "2022-09-07 10:00:00", "5000", "USD", "5000",
            "bank-A:source-4", "bank-A:central",
        ),
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="Use the real Mediator.")
    args = parser.parse_args()
    if args.live:
        tracing.enable()
    totals = []
    try:
        for number, case in enumerate(NEW_CASES, start=11):
            totals.append((number, case.title, *run_case(number, case, args.live)))
    finally:
        tracing.flush()
    print("=== RESULT")
    for number, title, passed, total in totals:
        print(f"Case {number}: {passed}/{total} · {title}")
    print(f"Findings as expected: {sum(t[2] for t in totals)}/{sum(t[3] for t in totals)}")
    if not args.live:
        print("Offline run: the outcomes come from the placeholder, not the Mediator.")


if __name__ == "__main__":
    main()
