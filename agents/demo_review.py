"""A made-up review for testing the interface without model calls.

demo_text_generator() stands in for the language model. It answers each step of the
review (drafts, revisions, defense reply, prosecution rebuttal, defense response and
mediator) with fixed text, citing real evidence IDs from the alert's own prompt, so the
result passes the same checks as a real review. The text is not an analysis of the alert.

Only for development: the case page offers it when DEMO_REVIEW=true is set in .env.
"""

from __future__ import annotations

import json
import re

from agents.llm import TextGenerator

_EVIDENCE_ID = re.compile(r'"id":\s*"([^"]+)"')
# Prefer the facts a reader recognises; fall back to whatever the prompt contains.
_PREFERRED = ("amount-usd", "payment-format", "reason-1", "country-to", "reg-")

DEMO_NOTE = "[Demo text, not an analysis.]"


def _pick_ids(user_prompt: str, count: int = 2) -> list[str]:
    ids = list(dict.fromkeys(_EVIDENCE_ID.findall(user_prompt)))
    preferred = [key for marker in _PREFERRED for key in ids if marker in key]
    chosen = list(dict.fromkeys(preferred + ids))[:count]
    if not chosen:
        raise ValueError("The demo review found no evidence IDs in the prompt.")
    return chosen


def _report(agent: str, ids: list[str]) -> str:
    claims = {
        "prosecution": [
            "The transfer amount and payment format are the factors the model weighted most.",
            "The cited regulation asks for closer monitoring of transfers like this one.",
        ],
        "defense": [
            "The cited facts show a single transfer, not a repeated pattern.",
            "Nothing in the evidence establishes where the funds came from.",
        ],
    }[agent]
    return json.dumps({
        "agent": agent,
        "findings": [
            {"claim": f"{claim} {DEMO_NOTE}", "evidence_ids": [ids[index % len(ids)]]}
            for index, claim in enumerate(claims)
        ],
    })


def demo_text_generator() -> TextGenerator:
    """A stand-in for the model that returns schema-valid, clearly labelled demo text."""

    def generate(system_prompt: str, user_prompt: str) -> str:
        ids = _pick_ids(user_prompt)
        if "impartial evidence mediator" in system_prompt:
            return json.dumps({
                "agent": "mediator",
                "findings": [
                    {
                        "prosecution_finding": 1,
                        "outcome": "partially_supported",
                        "assessment": f"The facts match the claim, but not its weight. {DEMO_NOTE}",
                        "evidence_ids": [ids[0]],
                        "open_questions": ["What was the documented purpose of the transfer?"],
                    },
                    {
                        "prosecution_finding": 2,
                        "outcome": "inconclusive",
                        "assessment": f"The passage applies only if risk is shown. {DEMO_NOTE}",
                        "evidence_ids": [ids[-1]],
                        "open_questions": ["Is there earlier activity between these accounts?"],
                    },
                ],
                # The mediator also answers for the whole case (two to four sentences).
                "open_questions": ["Who owns the accounts involved?"],
                # The demo note goes first: the sentence count needs a full stop before a capital.
                "summary": f"{DEMO_NOTE} The first point is partly supported. The second stays open.",
            })
        if "responding to Defense" in system_prompt:
            # Defense objected to both points: revise the first (it stays open for one more
            # reply) and withdraw the second (it closes).
            return json.dumps({
                "agent": "prosecution",
                "replies": [
                    {
                        "prosecution_finding": 1,
                        "position": "revise",
                        "claim": f"I narrow the concern to the amount and format. {DEMO_NOTE}",
                        "evidence_ids": [ids[0]],
                    },
                    {
                        "prosecution_finding": 2,
                        "position": "withdraw",
                        "claim": f"I withdraw this point: the passage alone shows no risk. {DEMO_NOTE}",
                        "evidence_ids": [ids[-1]],
                    },
                ],
            })
        if "giving the final response" in system_prompt:
            return json.dumps({
                "agent": "defense",
                "replies": [{
                    "prosecution_finding": 1,
                    "position": "agree",
                    "claim": f"I agree the amount is worth checking. {DEMO_NOTE}",
                    "evidence_ids": [ids[0]],
                }],
            })
        if "bounded AML debate round" in system_prompt:
            return json.dumps({
                "agent": "defense",
                "replies": [
                    {
                        "prosecution_finding": number,
                        "position": "qualify",
                        "claim": f"The fact is right, but it does not show intent. {DEMO_NOTE}",
                        "evidence_ids": [ids[0]],
                    }
                    for number in (1, 2)
                ],
            })
        agent = "prosecution" if "prosecution-side" in system_prompt else "defense"
        return _report(agent, ids)

    return generate
