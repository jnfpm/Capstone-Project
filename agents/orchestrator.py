"""Run independent reviews, optionally followed by one defense reply."""

from dataclasses import dataclass

from agents import tracing
from agents.case_context import CaseContext
from agents.contracts import (
    AgentReport,
    DefenseReply,
    MediatorResolution,
    validate_mediation,
    validate_report,
    validate_reply,
)
from agents.defense import create_report as create_defense_report
from agents.defense import create_reply as create_defense_reply
from agents.investigation_tools import Investigation, combined_context
from agents.llm import TextGenerator
from agents.mediator import create_resolution as create_mediator_resolution
from agents.prosecution import create_report as create_prosecution_report


@dataclass(frozen=True)
class DebateResult:
    """The two sides' reports for one case."""

    prosecution: AgentReport
    defense: AgentReport
    context: CaseContext | None = None


def review_case(
    context: CaseContext, *, text_generator: TextGenerator | None = None
) -> DebateResult:
    """Create both reports from the same evidence and validate their citations."""
    # Each role starts from the same alert. Neither sees the other tool results.
    first = Investigation(context)
    second = Investigation(context)
    # Each create_report call does two steps inside llm.py: draft, then edit.
    # Run prosecution first, then defense. Pass the same case to both.
    with tracing.observation("prosecution report"):
        prosecution = create_prosecution_report(
            context, text_generator=text_generator, investigation=first
        )
    # Do not pass prosecution here: defense must make its own assessment.
    with tracing.observation("defense report"):
        defense = create_defense_report(
            context, text_generator=text_generator, investigation=second
        )

    # Check both reports again at the point where they are combined.
    shared = combined_context(context, first, second)
    evidence = shared.evidence
    # An ID found only by the other side cannot justify an independent claim.
    validate_report(prosecution, first.seen if text_generator is None else evidence)
    validate_report(defense, second.seen if text_generator is None else evidence)
    # Keep this existing entry point independent. The optional debate has its
    # own function below, so old scripts do not silently spend another API call.
    return DebateResult(prosecution, defense, shared)


@dataclass(frozen=True)
class SingleRoundDebateResult:
    """Keep both original reports and the later reply as separate outputs."""

    prosecution: AgentReport
    defense: AgentReport
    defense_reply: DefenseReply
    context: CaseContext | None = None


def run_debate(
    context: CaseContext, *, text_generator: TextGenerator | None = None
) -> SingleRoundDebateResult:
    """Create independent reports, then ask defense to respond exactly once."""
    # review_case completes and validates BOTH reports before the reply begins.
    # The original defense report therefore cannot read prosecution's arguments.
    initial = review_case(context, text_generator=text_generator)
    context = initial.context or context
    with tracing.observation("defense reply"):
        reply = create_defense_reply(
            context, initial.prosecution, initial.defense, text_generator=text_generator
        ) # The future could add a loop here, but for now we only ask for one rebuttal
        validate_reply(reply, initial.prosecution, context.evidence)
    # There is no loop, judge or second rebuttal. If any stage fails, its error
    # reaches the caller; an incomplete debate is not returned as a success.
    return SingleRoundDebateResult(initial.prosecution, initial.defense, reply, context)
o 

@dataclass(frozen=True)
class MediatedDebateResult:
    """Keep the original debate and evidence-based mediation as separate outputs."""

    debate: SingleRoundDebateResult
    mediation: MediatorResolution


def run_mediated_debate(
    context: CaseContext, *, text_generator: TextGenerator | None = None
) -> MediatedDebateResult:
    """Run the existing debate, then synthesize each prosecution finding once."""
    debate = run_debate(context, text_generator=text_generator)
    context = debate.context or context
    with tracing.observation("mediator"):
        mediation = create_mediator_resolution(context, debate, text_generator=text_generator)
        validate_mediation(
            mediation,
            debate.prosecution,
            debate.defense,
            debate.defense_reply,
            context.evidence,
        )
    # Keep incomplete or invalid mediation visible as an error, never a success-shaped result.
    return MediatedDebateResult(debate=debate, mediation=mediation)
