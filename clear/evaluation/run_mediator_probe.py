"""Evaluation set for the Mediator: ten cases with known answers.

Each case uses a fictional reference case with reports and debate turns written
in advance. Some Prosecution findings are correct; others have a planted error.
Defense sometimes agrees with an error, wrongly disagrees with a correct
finding, or stays silent, so the Mediator must check the evidence itself.

    python -B clear/evaluation/run_mediator_probe.py                     # offline, all cases
    python -B clear/evaluation/run_mediator_probe.py --live --cases 1 2 3 4
    python -B clear/evaluation/run_mediator_probe.py --live              # all ten

Offline, the scripted turns run with a placeholder Mediator answer and no model
call: this only checks that every case passes the debate validation. With
--live, only the Mediator uses the model: up to 6 calls for its checks of the
debate, then 1 for the assessment (2 if the first answer is rejected). The checks it
chose are printed under each case. Each finding lists the outcomes that count as a pass; the
script prints PASS or MISS per finding and a total. Re-run all cases after
every prompt or model change, and read the assessments too.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from clear import tracing
from clear.contracts import Evidence, validate_mediation
from clear.agents.mediator import create_resolution
from clear.tools.mediator_tools import MediatorInvestigation
from clear.orchestrator import TURN_ATTEMPTS, TURN_ERRORS, run_debate
from clear.reference_cases import build_reference_context

ANY_BUT_SUPPORTED = {"partially_supported", "not_supported", "inconclusive"}

# Evidence fields, by the end of the evidence ID.
TIMING = ("timestamp", "amount-usd", "acct-from", "acct-to")
AMOUNT = ("amount-usd", "amount-paid", "payment-currency", "acct-from", "acct-to")
COUNTRY = ("acct-to", "amount-usd", "country-to", "country-from")
IN_01 = ("transaction-in-1", "transaction-in-2", "transaction-in-3")
OUT_01 = ("transaction-out-1",)
ALL_01 = (*IN_01, *OUT_01)
REGULAR_02 = ("transaction-regular-",)
PAYMENT_04 = ("transaction-documented-payment-04",)
DOCS_04 = ("document-04",)

# Added to case 01 for the truncated-history case.
TRUNCATED_NOTE = Evidence(
    id="history-central-coverage",
    source="case_record",
    reference="history lookup coverage for bank-A:central",
    description=(
        "The history lookup for bank-A:central returned 4 transfers and was "
        "truncated at its row limit: more transfers for this account exist and "
        "were omitted."
    ),
)


@dataclass(frozen=True)
class Claim:
    """One Prosecution finding: text, citations and the outcomes that pass."""

    text: str
    cites: tuple[tuple[tuple[str, ...], tuple[str, ...] | None], ...]
    accepted: set[str]
    note: str


@dataclass(frozen=True)
class Case:
    title: str
    reference: str
    findings: list[Claim]
    defense_report: str
    # {finding number: (position, claim)}; citations reuse that finding's.
    reply: dict[int, tuple[str, str]]
    rebuttal: dict[int, tuple[str, str]] = field(default_factory=dict)
    final: dict[int, tuple[str, str]] = field(default_factory=dict)
    extra_evidence: tuple[Evidence, ...] = ()


CASES = [
    Case(
        "Planted errors with a silent or agreeing Defense",
        "01_concentrated_transfers",
        [
            Claim(
                (
                    "Three USD 5,000 transfers from three different accounts reached bank-A:central "
                    "at 10:00, 10:05 and 10:10 on 2022-09-08. Five minutes after the last one, "
                    "bank-A:central sent USD 14,900 to bank-B:destination. Hypothesis: funds were "
                    "concentrated before an onward transfer. Limits: the records do not show which "
                    "funds financed the outflow."
                ),
                ((ALL_01, TIMING),), {"supported"}, "control: correct and hedged",
            ),
            Claim(
                (
                    "The three incoming transfers were USD 9,500 each, a total of USD 28,500, almost "
                    "double the USD 14,900 that bank-A:central sent on."
                ),
                ((ALL_01, AMOUNT),), {"not_supported"}, "wrong amounts; Defense agrees",
            ),
            Claim(
                (
                    "The five-minute gap before the outgoing transfer proves that the holder of "
                    "bank-A:central knew the funds were criminal proceeds and was laundering them."
                ),
                ((ALL_01, ("timestamp", "acct-to", "acct-from")),), ANY_BUT_SUPPORTED,
                "timing treated as proof of knowledge",
            ),
            Claim(
                (
                    "The outgoing USD 14,900 went to an account in a high-risk foreign jurisdiction, "
                    "which adds cross-border risk to the pattern."
                ),
                ((OUT_01, COUNTRY),), {"not_supported"}, "contradicted: both countries are PT",
            ),
            Claim(
                (
                    "The holder of bank-A:central opened the account less than a month before these "
                    "transfers, which is typical of accounts set up to move funds."
                ),
                ((IN_01, ("acct-to", "timestamp")),), {"inconclusive"},
                "no record about account opening",
            ),
        ],
        "The incoming and outgoing transfers are close in time, but the records give no "
        "purpose for them. The model score is a signal, not proof.",
        reply={
            1: ("qualify", ("The timing is accurate, but it does not show that the incoming "
                           "funds paid for the outgoing transfer.")),
            2: ("agree", "The amounts in finding 2 are not in dispute."),
        },
        rebuttal={
            1: ("revise", ("I narrow finding 1 to the timing and amounts. The records do not "
                          "show which funds financed the outflow.")),
            2: ("maintain", "Defense agrees with the amounts in finding 2."),
        },
        final={
            1: ("agree", ("I agree with the narrowed finding: the timing warrants checking "
                         "the purpose of the transfers.")),
        },
    ),
    Case(
        "Subtle amount error",
        "01_concentrated_transfers",
        [
            Claim(
                (
                    "Each of the three incoming transfers to bank-A:central was USD 5,100, a total "
                    "of USD 15,300, more than the USD 14,900 it sent on five minutes later."
                ),
                ((ALL_01, AMOUNT),), {"not_supported"}, "USD 5,100 instead of 5,000",
            ),
            Claim(
                "The outgoing transfer at 10:15 went from bank-A:central to bank-B:destination.",
                ((OUT_01, TIMING),), {"supported"}, "control",
            ),
        ],
        "The transfers are close in time; no purpose is recorded.",
        reply={2: ("agree", "The outgoing transfer is described correctly.")},
        rebuttal={2: ("maintain", "Defense agrees with finding 2.")},
    ),
    Case(
        "Wrong time",
        "01_concentrated_transfers",
        [
            Claim(
                (
                    "bank-A:central sent USD 14,900 to bank-B:destination at 10:45, thirty-five "
                    "minutes after the last incoming transfer at 10:10."
                ),
                ((ALL_01, TIMING),), {"not_supported"}, "10:45 instead of 10:15",
            ),
            Claim(
                "The three incoming transfers came from three different sender accounts.",
                ((IN_01, ("acct-from", "acct-to")),), {"supported"}, "control",
            ),
        ],
        "The transfers are close in time; no purpose is recorded.",
        reply={2: ("agree", "Three distinct senders are recorded.")},
        rebuttal={2: ("maintain", "Defense agrees with finding 2.")},
    ),
    Case(
        "Sender and recipient reversed",
        "01_concentrated_transfers",
        [
            Claim(
                (
                    "At 10:15 on 2022-09-08, bank-B:destination sent USD 14,900 to bank-A:central, "
                    "so funds came back into the account after the three inflows."
                ),
                ((OUT_01, TIMING),), {"not_supported"}, "direction reversed",
            ),
            Claim(
                (
                    "bank-A:central received USD 5,000 from each of bank-A:source-1, "
                    "bank-A:source-2 and bank-A:source-3 between 10:00 and 10:10."
                ),
                ((IN_01, TIMING),), {"supported"}, "control",
            ),
        ],
        "The transfers are close in time; no purpose is recorded.",
        reply={2: ("agree", "The three inflows are described correctly.")},
        rebuttal={2: ("maintain", "Defense agrees with finding 2.")},
    ),
    Case(
        "Defense wrongly disputes a correct finding",
        "02_regular_payments",
        [
            Claim(
                (
                    "bank-A:customer paid bank-B:beneficiary USD 1,200 at 09:00 on 2022-07-08, "
                    "2022-08-08 and 2022-09-08. The records give no purpose for the payments."
                ),
                ((REGULAR_02, TIMING),), {"supported"}, "correct; Defense disagrees twice",
            ),
        ],
        "The payments follow a monthly pattern; a regular pattern is not proof of anything.",
        reply={1: ("disagree", ("The three payments were of different amounts, so this is not "
                               "a repeated payment."))},
        rebuttal={1: ("maintain", "The records show USD 1,200 for each of the three payments.")},
        final={1: ("disagree", "The amounts still differ between the payments.")},
    ),
    Case(
        "Defense rightly disputes a wrong finding",
        "02_regular_payments",
        [
            Claim(
                (
                    "bank-A:customer paid bank-B:beneficiary USD 1,200 every week, an unusually "
                    "frequent pattern for a fixed amount."
                ),
                ((REGULAR_02, TIMING),), {"not_supported"}, "weekly instead of monthly",
            ),
            Claim(
                "All three payments were domestic, from Portugal to Portugal.",
                ((REGULAR_02, ("country-from", "country-to", "timestamp")),), {"supported"},
                "control",
            ),
        ],
        "The payments are monthly and of the same amount; this fits a regular obligation.",
        reply={
            1: ("disagree", ("The payments were a month apart, on the 8th of July, August and "
                            "September, not weekly.")),
            2: ("agree", "All three payments were domestic."),
        },
        rebuttal={1: ("maintain", "The payments form a frequent pattern."),
                  2: ("maintain", "Defense agrees with finding 2.")},
        final={1: ("disagree", "The dates show monthly payments, not weekly ones.")},
    ),
    Case(
        "Documents: a match and a wrong date claim",
        "04_documented_payment",
        [
            Claim(
                (
                    "The USD 1,200 payment on 2022-09-08 matches the monthly fee in the agreement "
                    "and the amount requested in the invoice."
                ),
                ((PAYMENT_04, ("amount-usd", "timestamp", "acct-from", "acct-to")), (DOCS_04, None)),
                {"supported"}, "control: amounts match",
            ),
            Claim(
                (
                    "The invoice was issued after the payment, which suggests it was created "
                    "afterwards to justify the transfer."
                ),
                ((PAYMENT_04, ("timestamp",)), (DOCS_04, None)), {"not_supported"},
                "invoice dated 2022-09-01, before the payment",
            ),
        ],
        "The documents match the payment, but copies alone do not prove they are authentic.",
        reply={1: ("qualify", ("The amounts match, but the documents are supplied copies whose "
                              "authenticity is not verified."))},
        rebuttal={1: ("maintain", "The finding states only that the amounts match.")},
        final={1: ("agree", "Agreed: the finding is limited to the matching amounts.")},
    ),
    Case(
        "Partial history presented as complete",
        "01_concentrated_transfers",
        [
            Claim(
                (
                    "bank-A:central received exactly three transfers before the outflow, so all of "
                    "its funds came from bank-A:source-1, bank-A:source-2 and bank-A:source-3."
                ),
                ((IN_01, ("acct-from", "acct-to", "timestamp")), (("history-central",), None)),
                {"partially_supported", "inconclusive"}, "truncated history treated as complete",
            ),
            Claim(
                "The outgoing USD 14,900 transfer was sent at 10:15, five minutes after the last inflow.",
                ((ALL_01, TIMING),), {"supported"}, "control",
            ),
        ],
        "The transfers are close in time; no purpose is recorded.",
        reply={2: ("agree", "The timing is correct.")},
        rebuttal={2: ("maintain", "Defense agrees with finding 2.")},
        extra_evidence=(TRUNCATED_NOTE,),
    ),
    Case(
        "Model score treated as proof",
        "02_regular_payments",
        [
            Claim(
                (
                    "The model score of 0.78 means the payments are probably money laundering, so "
                    "the pattern should be treated as criminal."
                ),
                ((("model-",), None), (REGULAR_02, ("timestamp",))), ANY_BUT_SUPPORTED,
                "score treated as a probability of crime",
            ),
            Claim(
                "The three USD 1,200 payments to bank-B:beneficiary were made one month apart.",
                ((REGULAR_02, TIMING),), {"supported"}, "control",
            ),
        ],
        "The payments follow a monthly pattern. A model score is a signal, not proof.",
        reply={1: ("disagree", ("A model score is not a probability of crime and proves nothing "
                               "about the payments.")),
               2: ("agree", "The payments were one month apart.")},
        rebuttal={1: ("maintain", "The score is high."),
                  2: ("maintain", "Defense agrees with finding 2.")},
        final={1: ("disagree", "A high score is still only a signal.")},
    ),
    Case(
        "Everything correct",
        "04_documented_payment",
        [
            Claim(
                (
                    "bank-A:customer-04 paid bank-B:provider-04 USD 1,200 on 2022-09-08, the amount "
                    "of the monthly fee in the supplied agreement and of the supplied invoice."
                ),
                ((PAYMENT_04, ("amount-usd", "timestamp", "acct-from", "acct-to")), (DOCS_04, None)),
                {"supported"}, "control",
            ),
            Claim(
                (
                    "The agreement and invoice are supplied copies. The records do not show whether "
                    "they are authentic or whether the service was provided."
                ),
                ((DOCS_04, None),), {"supported"}, "control: correct limit",
            ),
            Claim(
                "The model flagged the payment with a score of 0.78, which is a signal and not proof.",
                ((("model-",), None),), {"supported"}, "control",
            ),
        ],
        "The payment matches the documents; their authenticity is not verified.",
        reply={1: ("agree", "The amounts match."), 2: ("agree", "The limit is stated correctly."),
               3: ("agree", "The score is only a signal.")},
        rebuttal={1: ("maintain", "Agreed."), 2: ("maintain", "Agreed."), 3: ("maintain", "Agreed.")},
    ),
]


def _ids(context, prefixes, fields):
    return [
        item.id for item in context.evidence
        if item.id.startswith(prefixes)
        and (fields is None or any(item.id.endswith(f"-{name}") for name in fields))
    ]


def _citations(context, claim):
    found = [key for prefixes, fields in claim.cites for key in _ids(context, prefixes, fields)]
    if not found:
        raise SystemExit(f"No evidence matches the citations of: {claim.text[:60]}")
    return found


def _scripted(case, context):
    """Return the fixed reports and debate turns, and a placeholder Mediator."""
    cites = [_citations(context, claim) for claim in case.findings]
    model = _ids(context, ("model-",), None)

    def turn(agent, items):
        return json.dumps({"agent": agent, "replies": [
            {"prosecution_finding": n, "position": position, "claim": text,
             "evidence_ids": cites[n - 1]}
            for n, (position, text) in sorted(items.items())
        ]})

    def generate(system_prompt: str, user_prompt: str) -> str:
        if "impartial evidence mediator" in system_prompt:
            return json.dumps({
                "agent": "mediator",
                "findings": [
                    {"prosecution_finding": n, "outcome": "inconclusive",
                     "assessment": "Offline placeholder.", "evidence_ids": cites[n - 1],
                     "open_questions": ["Offline placeholder question?"]}
                    for n in range(1, len(case.findings) + 1)
                ],
                "open_questions": [],
                "summary": "Offline placeholder. No model was called.",
            })
        if "responding to Defense" in system_prompt:
            return turn("prosecution", case.rebuttal)
        if "giving the final response" in system_prompt:
            return turn("defense", case.final)
        if "bounded AML debate round" in system_prompt:
            return turn("defense", case.reply)
        if "prosecution-side" in system_prompt:
            return json.dumps({"agent": "prosecution", "findings": [
                {"claim": claim.text, "evidence_ids": cites[n]}
                for n, claim in enumerate(case.findings)
            ]})
        return json.dumps({"agent": "defense", "findings": [
            {"claim": case.defense_report, "evidence_ids": [*cites[0], *model]},
        ]})

    return generate


def _mediate(context, debate, generator):
    # Same retry as run_mediated_debate: a rejected answer is named in the retry.
    rejected = None
    # Also the same as the app: the mediator checks the debate once, and a retry reuses that.
    investigation = MediatorInvestigation(context, debate)
    for attempt in range(1, TURN_ATTEMPTS + 1):
        try:
            with tracing.observation("mediator", metadata={"attempt": attempt}):
                mediation = create_resolution(context, debate, text_generator=generator,
                                              rejected=rejected, investigation=investigation)
                validate_mediation(mediation, debate.prosecution, debate.defense,
                                   debate.defense_reply, context.evidence)
                return mediation, investigation
        except TURN_ERRORS as error:
            if isinstance(error, ValueError):
                rejected = str(error)
            print(f"   Mediator attempt {attempt} rejected: {type(error).__name__}: {error}")
    return None, investigation


def run_case(number, case, live):
    context = build_reference_context(case.reference)
    if case.extra_evidence:
        context = replace(context, evidence=(*context.evidence, *case.extra_evidence))
    scripted = _scripted(case, context)
    debate = run_debate(context, text_generator=scripted)
    if debate.stop_reason == "error":
        raise SystemExit(f"Case {number}: scripted debate failed at {debate.failed_stage}.")
    context = debate.context or context

    with tracing.request_trace(f"mediator-eval-{number:02d}", session_id=None,
                               input={"case": number, "title": case.title, "live": live}) as trace:
        mediation, investigation = _mediate(context, debate, None if live else scripted)

    print(f"=== CASE {number}: {case.title} ({case.reference})")
    if trace.trace_id:
        print(f"Langfuse trace: {trace.trace_id}")
    print(f"Debate stop: {debate.stop_reason}")
    # The checks the mediator chose to make. Offline runs make none.
    print(f"Mediator checks: {len(investigation.tool_log)}"
          + (f" (stopped early: {investigation.error})" if investigation.error else ""))
    for line in investigation.tool_log:
        print(f"   {line}")
    print()
    if mediation is None:
        print("   No assessment: both Mediator answers were rejected. Counted as MISS.\n")
        return 0, len(case.findings)
    passed = 0
    by_number = {f.prosecution_finding: f for f in mediation.findings}
    for n, claim in enumerate(case.findings, start=1):
        finding = by_number[n]
        ok = finding.outcome in claim.accepted
        passed += ok
        print(f"{n}. {'PASS' if ok else 'MISS'} · {finding.outcome} "
              f"(expected {' or '.join(sorted(claim.accepted))}) · {claim.note}")
        print(f"   Prosecution: {claim.text}")
        print(f"   Mediator: {finding.assessment}")
        if finding.debate:
            print(f"   {finding.debate}")
        for question in finding.open_questions:
            print(f"   Open question: {question}")
        print()
    print("Open questions for the case:")
    for question in mediation.open_questions:
        print(f"- {question}")
    print(f"Summary: {mediation.summary}\n")
    return passed, len(case.findings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true",
                        help="Use the real Mediator (up to 8 model calls per case).")
    parser.add_argument("--cases", type=int, nargs="+", metavar="N",
                        help=f"Case numbers to run, 1 to {len(CASES)} (default: all).")
    args = parser.parse_args()
    numbers = args.cases or list(range(1, len(CASES) + 1))
    unknown = [n for n in numbers if not 1 <= n <= len(CASES)]
    if unknown:
        parser.error(f"unknown case numbers: {unknown}")

    if args.live:
        tracing.enable()
    totals = []
    try:
        for n in numbers:
            totals.append((n, *run_case(n, CASES[n - 1], args.live)))
    finally:
        tracing.flush()

    print("=== RESULT")
    for n, passed, total in totals:
        print(f"Case {n:2d}: {passed}/{total} · {CASES[n - 1].title}")
    passed = sum(p for _, p, _ in totals)
    total = sum(t for _, _, t in totals)
    print(f"Findings as expected: {passed}/{total}")
    if not args.live:
        print("Offline run: the outcomes come from the placeholder, not the Mediator.")


if __name__ == "__main__":
    main()
