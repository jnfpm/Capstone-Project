"""Shared evidence and response types used by the agents."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

# Keep evidence sources consistent across all agent responses.
EvidenceSource = Literal["transaction", "case_record", "regulation", "model_output"]
AgentName = Literal["prosecution", "defense"]
MediatorOutcome = Literal["supported", "partially_supported", "not_supported", "inconclusive"]

# This is the answer format we send to Anthropic. Think of it as a blank form:
# the model must fill in the agent name, conclusions and evidence IDs.
# minItems=1 means "at least one". additionalProperties=False means "no extra fields".
# A correct form can still contain a wrong claim, so we also read the reports.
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
                    # Mirror the existing non-empty citation rule at the API boundary.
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

    # id: the label a report cites. description: the actual supplied fact.
    # source says what kind of record it is; reference points to its origin.
    id: str
    source: EvidenceSource
    reference: str
    description: str


@dataclass(frozen=True)
class Finding:
    """One claim and the evidence IDs that support it."""

    # Keep the sentence and its references together. Each conclusion must
    # have its own references, even if another conclusion used them already.
    claim: str
    evidence_ids: list[str]


@dataclass(frozen=True)
class AgentReport:
    """The shared response format for prosecution and defense."""

    agent: AgentName
    findings: list[Finding]


@dataclass(frozen=True)
class ReplyFinding:
    """One response to a numbered conclusion in the prosecution report."""

    # Number 1 means the first prosecution finding, not an evidence ID.
    prosecution_finding: int
    position: Literal["agree", "qualify", "disagree", "maintain", "revise", "withdraw"]
    claim: str
    evidence_ids: list[str]


@dataclass(frozen=True)
class DefenseReply:
    """One defense turn, kept separate from the independent report."""

    agent: Literal["defense"]
    replies: list[ReplyFinding]


@dataclass(frozen=True)
class ProsecutionRebuttal:
    """Each position describes what happens to the original prosecution claim."""

    agent: Literal["prosecution"]
    replies: list[ReplyFinding]


@dataclass(frozen=True)
class MediatorFinding:
    """The mediator's evidence-based assessment of one prosecution finding."""

    # This points to a conclusion, not an evidence item; factual claims cite IDs below.
    prosecution_finding: int
    outcome: MediatorOutcome
    assessment: str
    evidence_ids: list[str]
    open_questions: list[str]
    # How the debate treated the finding, written by the code from the recorded
    # positions, never by the model. In validation runs 3519372 v4 and 3391195
    # the model wrote "Prosecution maintained it" for points the rebuttal skipped.
    debate: str = ""


@dataclass(frozen=True)
class MediatorResolution:
    """A bounded synthesis that does not make a guilt or innocence determination."""

    agent: Literal["mediator"]
    findings: list[MediatorFinding]
    # Questions for the whole case, asked once instead of under every finding
    # (validation runs 3519372 v2 and 3254461 v6 repeated them per finding).
    open_questions: list[str] = field(default_factory=list)
    # A short case-level synthesis of the outcomes above, for the analyst.
    summary: str = ""


# Keep target range checks in Python: Anthropic structured outputs reject the
# JSON Schema ``minimum`` keyword. The validators below still enforce the range.
# The reply needs a different form from an independent report: every point
# must say which prosecution conclusion it addresses. Evidence stays separate.
DEFENSE_POSITIONS = ["agree", "qualify", "disagree"]
PROSECUTION_POSITIONS = ["maintain", "revise", "withdraw"]


def _reply_schema(speaker, positions):
    """Both speakers use the same fields but have different choices."""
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


MEDIATION_JSON_SCHEMA = {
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
        # Written after the findings, so the model assesses each point first.
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string", "minLength": 1},
    },
    "required": ["agent", "findings", "open_questions", "summary"],
    "additionalProperties": False,
}


def mediation_json_schema(finding_count: int) -> dict:
    """The mediation schema with one named, required entry per prosecution finding.

    A list can only require one item, and in test run 4208632 v2 the model closed
    the list after finding 1 of 3, twice. Structured output cannot leave out a
    required key, so the answer cannot end before every finding is assessed.
    The finding number comes from the key, as in finding_2.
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
    """Check response targets and citations, not whether the reasoning is true."""
    if prosecution.agent != "prosecution":
        raise ValueError("reply requires a prosecution report.")
    validate_report(prosecution, evidence)
    # Defense can reply to any original Prosecution finding, numbered from 1.
    targets = set(range(1, len(prosecution.findings) + 1))
    _validate_turn(reply, "defense", targets, evidence)


def _validate_turn(turn, speaker: AgentName, targets: set[int], evidence: Sequence[Evidence]) -> set[int]:
    """The original finding number stays the same even if other points are skipped."""
    if turn.agent != speaker:
        raise ValueError(f"reply agent must be '{speaker}'.")
    positions = DEFENSE_POSITIONS if speaker == "defense" else PROSECUTION_POSITIONS
    seen = set()
    for item in turn.replies:
        number = item.prosecution_finding
        # True must not count as finding 1.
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

    # Use the same non-empty claim and citation checks as the original reports.
    findings = [Finding(item.claim, item.evidence_ids) for item in turn.replies]
    validate_report(AgentReport(speaker, findings), evidence)
    return seen


def pending_findings(
    first: DefenseReply, rebuttal: ProsecutionRebuttal, evidence: Sequence[Evidence]
) -> set[int]:
    """Validate the rebuttal and apply the stopping rule without another model call.

    A skipped objection is not an error (validation run 3254461 v4): it stays out
    of the final turn, since Defense has nothing new to answer, and the mediator
    is told about it through unrebutted_objections.
    """
    positions = {item.prosecution_finding: item.position for item in first.replies}
    _validate_turn(rebuttal, "prosecution", set(positions), evidence)
    objections = {number for number, position in positions.items() if position != "agree"}

    # A revision always needs review. A withdrawn point never needs another reply.
    return {
        item.prosecution_finding for item in rebuttal.replies
        if item.position == "revise"
        or (item.position == "maintain" and item.prosecution_finding in objections)
    }


def unrebutted_objections(first: DefenseReply, rebuttal: ProsecutionRebuttal) -> set[int]:
    """Defense objections (qualify or disagree) that the rebuttal did not answer."""
    objections = {item.prosecution_finding for item in first.replies if item.position != "agree"}
    return objections - {item.prosecution_finding for item in rebuttal.replies}


def summary_sentences(text: str) -> int:
    """Count sentences: text that ends in . ! or ? before a capital letter or the end.

    The summary states no amounts or dates, so a full stop inside a number is rare.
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
    """One sentence on how the debate treated a finding, from the recorded positions only."""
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
    """Check the last turn and return the pending findings it left unanswered.

    Each reply must still target a pending finding once and cite real evidence.
    A skipped point is not an error: in validation run 3254461 the sides had
    already converged, Defense answered one of two pending points, and the whole
    review stopped before the mediator. The mediator now assesses every finding
    and is told which points had no final reply.
    """
    return pending - _validate_turn(response, "defense", pending, evidence)


def validate_mediation(
    resolution: MediatorResolution,
    prosecution: AgentReport,
    defense: AgentReport,
    reply: DefenseReply,
    evidence: Sequence[Evidence],
) -> None:
    """Validate targets and evidence while leaving the truth of conclusions to review."""
    if resolution.agent != "mediator":
        raise ValueError("resolution agent must be 'mediator'.")
    if defense.agent != "defense":
        raise ValueError("mediation requires a defense report.")

    # All inputs are checked before the mediator's output is trusted.
    validate_report(prosecution, evidence)
    validate_report(defense, evidence)
    validate_reply(reply, prosecution, evidence)

    expected_targets = set(range(1, len(prosecution.findings) + 1))
    seen_targets = set()
    for item in resolution.findings:
        target = item.prosecution_finding
        # bool is an int subclass, but cannot identify a valid finding number.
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

        # Reuse report validation so mediator citations obey the same evidence-ID rules.
        validate_report(
            AgentReport(
                "prosecution",
                [Finding(claim=item.assessment, evidence_ids=item.evidence_ids)],
            ),
            evidence,
        )

    if seen_targets != expected_targets:
        # Name the gap, so the retry can tell the model what to add
        # (test run 4208632 v2 assessed only finding 1 of 3, twice).
        missing = ", ".join(str(number) for number in sorted(expected_targets - seen_targets))
        raise ValueError(
            f"mediation must assess every prosecution finding; missing: {missing}."
        )
    if not isinstance(resolution.summary, str) or not resolution.summary.strip():
        raise ValueError("mediation needs a case summary.")
    # The prompt asks for two to four sentences, but validation run 3519372 v5
    # returned "x" and run 3271585 returned five. A rejected answer is retried.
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
    """Raise ValueError if a report is incomplete or cites unknown evidence."""
    if report.agent not in ("prosecution", "defense"):
        raise ValueError("agent must be 'prosecution' or 'defense'.")

    # Build the set of valid evidence IDs and reject ambiguous IDs.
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

    # Every finding must make a claim that points to supplied evidence.
    if not report.findings:
        raise ValueError("report must contain at least one finding.")
    for number, finding in enumerate(report.findings, start=1):
        if not finding.claim.strip():
            raise ValueError(f"finding {number} needs a claim.")
        if not finding.evidence_ids:
            raise ValueError(f"finding {number} must cite at least one evidence ID.")
        # This asks "does the cited ID exist?", not "does it prove the sentence?"
        # Checking what the sentence means is a separate evaluation task.
        unknown_ids = set(finding.evidence_ids) - evidence_ids
        if unknown_ids:
            raise ValueError(
                f"finding {number} cites unknown evidence IDs: {sorted(unknown_ids)!r}."
            )
