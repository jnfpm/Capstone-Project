"""What the evidence and every AI answer must look like, and the checks they have to pass.

Nothing here calls the AI. We only describe the answers and reject the ones that don't fit.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

# The only values we accept for each of these, so everyone uses the same words.
EvidenceSource = Literal["transaction", "case_record", "regulation", "model_output"]
AgentName = Literal["prosecution", "defense"]
MediatorOutcome = Literal["supported", "partially_supported", "not_supported", "inconclusive"]

# This is the answer format we send to Anthropic. Think of it as a blank form: the model
# fills in who it is, its conclusions and the evidence IDs behind each one.
# minItems=1 means "at least one". additionalProperties=False means "no extra fields".
# A form can be filled in correctly and still make a wrong claim.
REPORT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "agent": {"type": "string", "enum": ["prosecution", "defense"]},
        "findings": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    # validate_report wants at least one citation too, so we ask for it here.
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                },
                "required": ["claim", "evidence_ids"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["agent", "findings"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Evidence:
    """One fact the agents may use to support their findings."""

    # The id is the label a report cites, and the description is the fact itself.
    # The source says what kind of record it is, and the reference says where it came from.
    id: str
    source: EvidenceSource
    reference: str
    description: str


@dataclass(frozen=True)
class Finding:
    """One claim and the evidence IDs that support it."""

    # Every claim carries its own evidence, even if another claim already cited the same fact.
    claim: str
    evidence_ids: list[str]


@dataclass(frozen=True)
class AgentReport:
    """A full report. Prosecution and defense both use this same format."""

    agent: AgentName
    findings: list[Finding]


@dataclass(frozen=True)
class ReplyFinding:
    """One answer to one point of the prosecution report."""

    # This is the number of the point: 1 is the prosecution's first finding.
    prosecution_finding: int
    position: Literal["agree", "qualify", "disagree", "maintain", "revise", "withdraw"]
    claim: str
    evidence_ids: list[str]


@dataclass(frozen=True)
class DefenseReply:
    """What the defense says in one debate turn. Its own report stays separate."""

    agent: Literal["defense"]
    replies: list[ReplyFinding]


@dataclass(frozen=True)
class ProsecutionRebuttal:
    """The prosecution's answer: does it maintain, revise or withdraw each point?"""

    agent: Literal["prosecution"]
    replies: list[ReplyFinding]


@dataclass(frozen=True)
class MediatorFinding:
    """What the mediator concludes about one prosecution finding, based on the evidence."""

    # The number of the finding being assessed. The evidence is cited in evidence_ids.
    prosecution_finding: int
    outcome: MediatorOutcome
    assessment: str
    evidence_ids: list[str]
    open_questions: list[str]
    # What each side did with this finding. Our code writes this, not the model: when we let
    # the model do it, it said "Prosecution maintained it" about points nobody had answered.
    debate: str = ""


@dataclass(frozen=True)
class MediatorResolution:
    """The mediator's full answer. It never says whether anyone is guilty or innocent."""

    agent: Literal["mediator"]
    findings: list[MediatorFinding]
    # Questions about the whole case go here once. Without this field, the model
    # repeated the same questions under every finding.
    open_questions: list[str] = field(default_factory=list)
    # A few sentences that sum up the case for the analyst.
    summary: str = ""


# The positions each side can take on a point during the debate.
DEFENSE_POSITIONS = ["agree", "qualify", "disagree"]
PROSECUTION_POSITIONS = ["maintain", "revise", "withdraw"]


def _reply_schema(speaker, positions):
    """Build the blank form for a debate turn.

    Both sides fill in the same fields, but each has its own positions to choose from.
    """
    # We can't ask for "a number from 1 to 3" here, because Anthropic doesn't accept
    # ``minimum`` in a schema. _validate_turn checks the number when the answer comes back.
    return {
        "type": "object",
        "properties": {
            "agent": {"type": "string", "enum": [speaker]},
            "replies": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "prosecution_finding": {"type": "integer"},
                        "position": {"type": "string", "enum": positions},
                        "claim": {"type": "string", "minLength": 1},
                        "evidence_ids": {
                            "type": "array", "minItems": 1,
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["prosecution_finding", "position", "claim", "evidence_ids"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["agent", "replies"],
        "additionalProperties": False,
    }


REPLY_JSON_SCHEMA = _reply_schema("defense", DEFENSE_POSITIONS)
REBUTTAL_JSON_SCHEMA = _reply_schema("prosecution", PROSECUTION_POSITIONS)


MEDIATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent": {"type": "string", "enum": ["mediator"]},
        "findings": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "prosecution_finding": {"type": "integer"},
                    "outcome": {
                        "type": "string",
                        "enum": [
                            "supported",
                            "partially_supported",
                            "not_supported",
                            "inconclusive",
                        ],
                    },
                    "assessment": {"type": "string", "minLength": 1},
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                    "open_questions": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "prosecution_finding",
                    "outcome",
                    "assessment",
                    "evidence_ids",
                    "open_questions",
                ],
                "additionalProperties": False,
            },
        },
        # These come last so the model looks at each point before summing up the case.
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string", "minLength": 1},
    },
    "required": ["agent", "findings", "open_questions", "summary"],
    "additionalProperties": False,
}


def mediation_json_schema(finding_count: int) -> dict:
    """Build the mediator's form, with one required entry for each prosecution finding.

    With a plain list we can only ask for "at least one", and the model sometimes stopped
    after the first finding. So we give each finding its own required field (finding_1,
    finding_2...), and the model can't finish without filling in all of them.
    """
    item = MEDIATION_JSON_SCHEMA["properties"]["findings"]["items"]
    entry = {
        **item,
        "properties": {
            name: rule for name, rule in item["properties"].items()
            if name != "prosecution_finding"
        },
        "required": [name for name in item["required"] if name != "prosecution_finding"],
    }
    keys = [f"finding_{number}" for number in range(1, finding_count + 1)]
    findings = {
        "type": "object",
        "properties": {key: entry for key in keys},
        "required": keys,
        "additionalProperties": False,
    }
    return {
        **MEDIATION_JSON_SCHEMA,
        "properties": {**MEDIATION_JSON_SCHEMA["properties"], "findings": findings},
    }


def validate_reply(
    reply: DefenseReply, prosecution: AgentReport, evidence: Sequence[Evidence]
) -> None:
    """Check that the defense answers real points and cites real evidence.

    We don't check whether its reasoning is right.
    """
    if prosecution.agent != "prosecution":
        raise ValueError("reply requires a prosecution report.")
    validate_report(prosecution, evidence)
    # The defense can answer any of the prosecution's findings, counting from 1.
    targets = set(range(1, len(prosecution.findings) + 1))
    _validate_turn(reply, "defense", targets, evidence)


def _validate_turn(turn, speaker: AgentName, targets: set[int], evidence: Sequence[Evidence]) -> set[int]:
    """Check one debate turn from either side and return the points it answered.

    Findings keep their original number, even when some of them are skipped.
    """
    if turn.agent != speaker:
        raise ValueError(f"reply agent must be '{speaker}'.")
    positions = DEFENSE_POSITIONS if speaker == "defense" else PROSECUTION_POSITIONS
    seen = set()
    for item in turn.replies:
        number = item.prosecution_finding
        # Python treats True as the number 1, so we make sure it's really a number.
        if type(number) is not int or number not in targets:
            raise ValueError("reply targets an unknown prosecution finding.")
        if number in seen:
            raise ValueError("combine replies to the same prosecution finding.")
        seen.add(number)
        if item.position not in positions:
            raise ValueError(f"reply position must be one of {positions}.")
        if not isinstance(item.claim, str) or not isinstance(item.evidence_ids, list) or not all(
            isinstance(key, str) for key in item.evidence_ids
        ):
            raise ValueError("Each reply needs a text claim and a list of evidence IDs.")

    # Claims and citations follow the same rules as in a report, so we reuse that check.
    findings = [Finding(item.claim, item.evidence_ids) for item in turn.replies]
    validate_report(AgentReport(speaker, findings), evidence)
    return seen


def pending_findings(
    first: DefenseReply, rebuttal: ProsecutionRebuttal, evidence: Sequence[Evidence]
) -> set[int]:
    """Check the rebuttal and work out which points the defense still has to answer.

    If there are none, the debate ends here. The prosecution is allowed to skip an objection:
    the defense then has nothing new to answer, so the point isn't pending. The mediator
    still hears about it, through unrebutted_objections.
    """
    positions = {item.prosecution_finding: item.position for item in first.replies}
    _validate_turn(rebuttal, "prosecution", set(positions), evidence)
    objections = {number for number, position in positions.items() if position != "agree"}

    # A revised point is new, so the defense gets to answer it. A maintained point only
    # comes back if the defense had objected. A withdrawn point is closed.
    return {
        item.prosecution_finding for item in rebuttal.replies
        if item.position == "revise"
        or (item.position == "maintain" and item.prosecution_finding in objections)
    }


def unrebutted_objections(first: DefenseReply, rebuttal: ProsecutionRebuttal) -> set[int]:
    """Find the defense's objections that the prosecution never answered."""
    objections = {item.prosecution_finding for item in first.replies if item.position != "agree"}
    return objections - {item.prosecution_finding for item in rebuttal.replies}


def summary_sentences(text: str) -> int:
    """Count the sentences in the mediator's summary.

    A sentence ends in . ! or ? followed by a capital letter or the end of the text.
    It's a simple count, but the summary has no amounts or dates to confuse it.
    """
    return len(re.findall(r"\w[^.!?]*[.!?]+(?=\s+[A-Z(\"']|\s*$)", text.strip()))


_DEFENSE_WORDS = {"agree": "agreed", "qualify": "qualified it", "disagree": "disagreed"}
_PROSECUTION_WORDS = {"maintain": "maintained it", "revise": "revised it", "withdraw": "withdrew it"}


def debate_record(
    number: int,
    reply: DefenseReply,
    rebuttal: ProsecutionRebuttal | None = None,
    response: DefenseReply | None = None,
) -> str:
    """Write one sentence on what each side did with a finding, using the saved positions."""
    def position(turn, target):
        if turn is None:
            return None
        return next((item.position for item in turn.replies if item.prosecution_finding == target), None)

    first = position(reply, number)
    defense = f"Defense {_DEFENSE_WORDS[first]}" if first else "Defense did not address it"
    final = position(response, number)
    if final:
        defense += f", then {_DEFENSE_WORDS[final].removesuffix(' it')} in its final response"

    answer = position(rebuttal, number)
    if answer:
        prosecution = f"Prosecution {_PROSECUTION_WORDS[answer]}"
    elif rebuttal is None:
        prosecution = "Prosecution had no rebuttal turn"
    elif first in ("qualify", "disagree"):
        prosecution = "Prosecution did not reply to the objection"
    else:
        prosecution = "Prosecution did not reply"
    return f"Debate: {defense}; {prosecution}."


def validate_final_response(
    response: DefenseReply, pending: set[int], evidence: Sequence[Evidence]
) -> set[int]:
    """Check the defense's last turn and return the pending points it didn't answer.

    Skipping a point is fine. We used to reject it, and a whole review could stop because of
    one missing answer. Now the mediator is told which points had no final reply.
    """
    return pending - _validate_turn(response, "defense", pending, evidence)


def validate_mediation(
    resolution: MediatorResolution,
    prosecution: AgentReport,
    defense: AgentReport,
    reply: DefenseReply,
    evidence: Sequence[Evidence],
) -> None:
    """Check that the mediator assessed every finding and cited real evidence.

    Whether its conclusions are right is for the analyst to judge.
    """
    if resolution.agent != "mediator":
        raise ValueError("resolution agent must be 'mediator'.")
    if defense.agent != "defense":
        raise ValueError("mediation requires a defense report.")

    # The mediator's answer builds on these three, so we check them first.
    validate_report(prosecution, evidence)
    validate_report(defense, evidence)
    validate_reply(reply, prosecution, evidence)

    expected_targets = set(range(1, len(prosecution.findings) + 1))
    seen_targets = set()
    for item in resolution.findings:
        target = item.prosecution_finding
        # As in _validate_turn, True must not count as finding 1.
        if type(target) is not int or target not in expected_targets:
            raise ValueError("mediation targets an unknown prosecution finding.")
        if target in seen_targets:
            raise ValueError("mediation must assess each prosecution finding once.")
        seen_targets.add(target)
        if item.outcome not in (
            "supported",
            "partially_supported",
            "not_supported",
            "inconclusive",
        ):
            raise ValueError("unsupported mediation outcome.")
        if not isinstance(item.assessment, str) or not item.assessment.strip():
            raise ValueError(f"mediation finding {target} needs an assessment.")
        if (
            not isinstance(item.evidence_ids, list)
            or not item.evidence_ids
            or not all(isinstance(evidence_id, str) for evidence_id in item.evidence_ids)
        ):
            raise ValueError(f"mediation finding {target} must cite original evidence.")
        if not isinstance(item.open_questions, list) or any(
            not isinstance(question, str) or not question.strip()
            for question in item.open_questions
        ):
            raise ValueError(f"mediation finding {target} has an invalid open question.")
        if item.outcome == "inconclusive" and not item.open_questions:
            raise ValueError(
                f"inconclusive mediation finding {target} must identify an open question."
            )

        # The mediator's citations follow the same rules as a report's. We put its assessment
        # in a small report just to reuse that check, so "prosecution" means nothing here.
        validate_report(
            AgentReport(
                "prosecution",
                [Finding(claim=item.assessment, evidence_ids=item.evidence_ids)],
            ),
            evidence,
        )

    if seen_targets != expected_targets:
        # We say which ones are missing, so the second attempt can tell the model what to add.
        missing = ", ".join(str(number) for number in sorted(expected_targets - seen_targets))
        raise ValueError(
            f"mediation must assess every prosecution finding; missing: {missing}."
        )
    if not isinstance(resolution.summary, str) or not resolution.summary.strip():
        raise ValueError("mediation needs a case summary.")
    # The prompt asks for two to four sentences, but the model doesn't always listen:
    # we've had a summary that was just "x". If we reject it, the mediator is asked again.
    sentences = summary_sentences(resolution.summary)
    if not 2 <= sentences <= 4:
        raise ValueError(
            f"the case summary must have two to four sentences, not {sentences}."
        )
    if not isinstance(resolution.open_questions, list) or any(
        not isinstance(question, str) or not question.strip()
        for question in resolution.open_questions
    ):
        raise ValueError("mediation has an invalid case open question.")


def validate_report(report: AgentReport, evidence: Sequence[Evidence]) -> None:
    """Reject a report that is incomplete or cites evidence that doesn't exist."""
    if report.agent not in ("prosecution", "defense"):
        raise ValueError("agent must be 'prosecution' or 'defense'.")

    # First we check the evidence and collect its IDs. If two facts shared an ID,
    # we couldn't tell which one a report was citing.
    evidence_ids = set()
    for item in evidence:
        if not item.id.strip():
            raise ValueError("evidence IDs cannot be empty.")
        if item.id in evidence_ids:
            raise ValueError(f"duplicate evidence ID: {item.id!r}.")
        if item.source not in (
            "transaction",
            "case_record",
            "regulation",
            "model_output",
        ):
            raise ValueError(f"unsupported evidence source: {item.source!r}.")
        if not item.reference.strip() or not item.description.strip():
            raise ValueError(f"evidence {item.id!r} needs a reference and description.")
        evidence_ids.add(item.id)

    # Then every finding needs a claim and at least one piece of evidence behind it.
    if not report.findings:
        raise ValueError("report must contain at least one finding.")
    for number, finding in enumerate(report.findings, start=1):
        if not finding.claim.strip():
            raise ValueError(f"finding {number} needs a claim.")
        if not finding.evidence_ids:
            raise ValueError(f"finding {number} must cite at least one evidence ID.")
        # We only check that the evidence exists, not that it proves the claim.
        # How good the claims are is something we measure in the evaluation.
        unknown_ids = set(finding.evidence_ids) - evidence_ids
        if unknown_ids:
            raise ValueError(
                f"finding {number} cites unknown evidence IDs: {sorted(unknown_ids)!r}."
            )
