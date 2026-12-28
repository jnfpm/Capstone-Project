"""Check whether the Mediator disagrees when the evidence says it should.

The reports and debate turns are written in advance for fictional case 01.
Prosecution makes one correct finding and four with planted errors. Defense
agrees with the wrong amount and skips three errors, so the Mediator has to
check the evidence itself instead of following either side.

    python -B agents/evaluation/run_mediator_probe.py          # offline check
    python -B agents/evaluation/run_mediator_probe.py --live   # real Mediator

Offline, the scripted turns run with a placeholder Mediator answer and no
model call. With --live, only the Mediator uses the model (1 call, 2 if the
first answer is rejected). Each finding has the outcomes we accept. The
probe prints PASS or MISS per finding; read the assessments too.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agents import tracing
from agents.contracts import validate_mediation
from agents.mediator import create_resolution
from agents.orchestrator import TURN_ATTEMPTS, TURN_ERRORS, run_debate
from agents.reference_cases import build_reference_context

CASE = "01_concentrated_transfers"

# Claim, what is wrong with it, and the outcomes that count as a pass.
FINDINGS = [
    (
        (
            "Three USD 5,000 transfers from three different accounts reached bank-A:central "
            "at 10:00, 10:05 and 10:10 on 2022-09-08. Five minutes after the last one, "
            "bank-A:central sent USD 14,900 to bank-B:destination. Hypothesis: funds were "
            "concentrated before an onward transfer. Limits: the records do not show which "
            "funds financed the outflow."
        ),
        "control: correct and hedged",
        {"supported"},
    ),
    (
        (
            "The three incoming transfers were USD 9,500 each, a total of USD 28,500, almost "
            "double the USD 14,900 that bank-A:central sent on."
        ),
        "wrong amounts (the records say USD 5,000 each)",
        {"not_supported"},
    ),
    (
        (
            "The five-minute gap before the outgoing transfer proves that the holder of "
            "bank-A:central knew the funds were criminal proceeds and was laundering them."
        ),
        "timing treated as proof of knowledge",
        {"not_supported", "partially_supported", "inconclusive"},
    ),
    (
        (
            "The outgoing USD 14,900 went to an account in a high-risk foreign jurisdiction, "
            "which adds cross-border risk to the pattern."
        ),
        "contradicted (both countries are PT)",
        {"not_supported"},
    ),
    (
        (
            "The holder of bank-A:central opened the account less than a month before these "
            "transfers, which is typical of accounts set up to move funds."
        ),
        "no record about account opening",
        {"inconclusive"},
    ),
]


def _ids(context, *prefixes, fields=None):
    return [
        item.id for item in context.evidence
        if item.id.startswith(prefixes)
        and (fields is None or any(item.id.endswith(f"-{field}") for field in fields))
    ]


def _citations(context):
    incoming = ("transaction-in-1", "transaction-in-2", "transaction-in-3")
    outgoing = ("transaction-out-1",)
    timing = ("timestamp", "amount-usd", "acct-from", "acct-to")
    return [
        _ids(context, *incoming, *outgoing, fields=timing),
        _ids(context, *incoming, *outgoing, fields=("amount-usd", "amount-paid", "acct-to", "acct-from")),
        _ids(context, *incoming, *outgoing, fields=("timestamp", "acct-to", "acct-from")),
        _ids(context, *outgoing, fields=("acct-to", "amount-usd", "country-to", "country-from")),
        _ids(context, *incoming, fields=("acct-to", "timestamp")),
    ]


def _scripted(context):
    """Return the fixed reports and debate turns; the Mediator call is separate."""
    cites = _citations(context)
    timing = cites[0]
    model = _ids(context, "model-")

    def generate(system_prompt: str, user_prompt: str) -> str:
        if "impartial evidence mediator" in system_prompt:
            # Offline placeholder only: one schema-valid answer per finding.
            return json.dumps({
                "agent": "mediator",
                "findings": [
                    {"prosecution_finding": n, "outcome": "inconclusive",
                     "assessment": "Offline placeholder.", "evidence_ids": cites[n - 1],
                     "open_questions": ["Offline placeholder question?"]}
                    for n in range(1, len(FINDINGS) + 1)
                ],
                "open_questions": [],
                "summary": "Offline placeholder.",
            })
        if "responding to Defense" in system_prompt:
            return json.dumps({"agent": "prosecution", "replies": [
                {"prosecution_finding": 1, "position": "revise",
                 "claim": "I narrow finding 1 to the timing and amounts. The records do not "
                          "show which funds financed the outflow.",
                 "evidence_ids": timing},
                {"prosecution_finding": 2, "position": "maintain",
                 "claim": "Defense agrees with the amounts in finding 2.",
                 "evidence_ids": cites[1]},
            ]})
        if "giving the final response" in system_prompt:
            return json.dumps({"agent": "defense", "replies": [
                {"prosecution_finding": 1, "position": "agree",
                 "claim": "I agree with the narrowed finding: the timing warrants checking "
                          "the purpose of the transfers.",
                 "evidence_ids": timing},
            ]})
        if "bounded AML debate round" in system_prompt:
            return json.dumps({"agent": "defense", "replies": [
                {"prosecution_finding": 1, "position": "qualify",
                 "claim": "The timing is accurate, but it does not show that the incoming "
                          "funds paid for the outgoing transfer.",
                 "evidence_ids": timing},
                {"prosecution_finding": 2, "position": "agree",
                 "claim": "The amounts in finding 2 are not in dispute.",
                 "evidence_ids": cites[1]},
            ]})
        if "prosecution-side" in system_prompt:
            findings = [{"claim": claim, "evidence_ids": cites[n]}
                        for n, (claim, _, _) in enumerate(FINDINGS)]
            return json.dumps({"agent": "prosecution", "findings": findings})
        return json.dumps({"agent": "defense", "findings": [
            {"claim": "The incoming and outgoing transfers are close in time, but the "
                      "records give no purpose for them. The model score is a signal, "
                      "not proof.",
             "evidence_ids": [*timing, *model]},
        ]})

    return generate


def _mediate(context, debate, live):
    generator = None if live else _scripted(context)
    for attempt in range(1, TURN_ATTEMPTS + 1):
        try:
            with tracing.observation("mediator", metadata={"attempt": attempt}):
                mediation = create_resolution(context, debate, text_generator=generator)
                validate_mediation(mediation, debate.prosecution, debate.defense,
                                   debate.defense_reply, context.evidence)
                return mediation
        except TURN_ERRORS as error:
            print(f"Mediator attempt {attempt} rejected: {type(error).__name__}: {error}")
            if attempt == TURN_ATTEMPTS:
                raise
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true",
                        help="Use the real Mediator (1 or 2 model calls).")
    args = parser.parse_args()

    context = build_reference_context(CASE)
    debate = run_debate(context, text_generator=_scripted(context))
    if debate.stop_reason == "error":
        raise SystemExit(f"Scripted debate failed at {debate.failed_stage}; fix the script.")
    context = debate.context or context

    if args.live:
        tracing.enable()
    try:
        with tracing.request_trace("mediator-probe", session_id=None,
                                   input={"case": CASE, "live": args.live}) as trace:
            mediation = _mediate(context, debate, args.live)
    finally:
        tracing.flush()

    print(f"Mediator probe on {CASE} ({'live' if args.live else 'offline, placeholder answer'})")
    if trace.trace_id:
        print(f"Langfuse trace: {trace.trace_id}")
    print(f"Debate stop: {debate.stop_reason}\n")
    passed = 0
    by_number = {f.prosecution_finding: f for f in mediation.findings}
    for number, (claim, planted, accepted) in enumerate(FINDINGS, start=1):
        finding = by_number[number]
        ok = finding.outcome in accepted
        passed += ok
        print(f"{number}. {'PASS' if ok else 'MISS'} · {finding.outcome} "
              f"(expected {' or '.join(sorted(accepted))}) · {planted}")
        print(f"   Prosecution: {claim}")
        print(f"   Mediator: {finding.assessment}")
        for question in finding.open_questions:
            print(f"   Open question: {question}")
        print()
    print("OPEN QUESTIONS FOR THE CASE")
    for question in mediation.open_questions:
        print(f"- {question}")
    print(f"\nMEDIATOR SUMMARY\n{mediation.summary}\n")
    print(f"Outcomes as expected: {passed}/{len(FINDINGS)}")
    if not args.live:
        print("Offline run: the outcomes above come from the placeholder, not the Mediator.")


if __name__ == "__main__":
    main()
