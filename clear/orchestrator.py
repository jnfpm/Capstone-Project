"""Run independent reviews, optionally followed by a two-round debate."""

from dataclasses import asdict, dataclass, replace

from anthropic import APIError as AnthropicAPIError
from google.genai.errors import APIError as GoogleAPIError
from httpx import TransportError

from clear import tracing
from clear.case_context import CaseContext
from clear.contracts import (
    AgentReport,
    DefenseReply,
    MediatorResolution,
    ProsecutionRebuttal,
    pending_findings,
    unrebutted_objections,
    validate_final_response,
    validate_mediation,
    validate_reply,
    validate_report,
)
from clear.agents.defense import create_report as create_defense_report
from clear.agents.defense import create_reply as create_defense_reply
from clear.tools.investigation_tools import Investigation, combined_context
from clear.llm import TextGenerator, generate_followup
from clear.agents.mediator import create_resolution as create_mediator_resolution
from clear.agents.prosecution import create_report as create_prosecution_report


# A model turn can fail at the provider, on the network, or when its answer is
# rejected by validation (ValueError). The debate and the mediator catch these.
TURN_ERRORS = (
    AnthropicAPIError,
    GoogleAPIError,
    TransportError,
    ConnectionError,
    TimeoutError,
    RuntimeError,
    ValueError,
)


@dataclass(frozen=True)
class DebateResult:
    """The two sides' reports for one case."""

    prosecution: AgentReport
    defense: AgentReport
    context: CaseContext | None = None
    defense_reply: DefenseReply | None = None
    prosecution_rebuttal: ProsecutionRebuttal | None = None
    defense_response: DefenseReply | None = None
    rounds_completed: int = 0
    stop_reason: str | None = None
    failed_stage: str | None = None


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


# A rejected or failed turn is asked once more with the same prompt. In
# validation run 3254461 v5 the defense reply cited E1718 in a packet of
# E1 to E251. That one wrong key out of 65 rejected the turn, and the debate
# stopped before the mediator. Mistakes like this vary from call to call.
TURN_ATTEMPTS = 2


def _attempt(stage, step):
    """Run one model turn up to TURN_ATTEMPTS times and return its value.

    step() makes the call, validates the answer and returns
    (value, traced output or None, metadata).
    Each attempt is its own traced step, so a trace shows the retry and the
    exact error of the rejected answer. The last error is raised unchanged.
    """
    for attempt in range(1, TURN_ATTEMPTS + 1):
        try:
            with tracing.observation(stage, metadata={"attempt": attempt}) as span:
                value, output, metadata = step()
                if output is not None:
                    span.update(output=asdict(output))
                span.update(metadata={"attempt": attempt, **metadata})
                return value
        except TURN_ERRORS:
            if attempt == TURN_ATTEMPTS:
                raise


def run_debate(
    context: CaseContext, *, text_generator: TextGenerator | None = None
) -> DebateResult:
    """Start only after both independent reports have passed validation."""
    result = review_case(context, text_generator=text_generator)
    context = result.context or context
    evidence = context.evidence
    with tracing.observation("debate") as trace:
        # Save a turn only after validation. On failure the last valid result survives.
        stage = "defense_reply"
        try:
            def reply():
                first = create_defense_reply(
                    context, result.prosecution, result.defense, text_generator=text_generator
                )
                validate_reply(first, result.prosecution, evidence)
                return first, first, {}

            first = _attempt(stage, reply)
            result = replace(result, defense_reply=first, rounds_completed=1)

            # Prosecution always gets a turn, even when Defense agrees throughout.
            stage = "prosecution_rebuttal"

            def rebut():
                rebuttal = generate_followup(
                    evidence, result.prosecution, first, text_generator=text_generator
                )
                pending = pending_findings(first, rebuttal, evidence)
                return (rebuttal, pending), rebuttal, {
                    "pending": sorted(pending),
                    "unrebutted": sorted(unrebutted_objections(first, rebuttal)),
                }

            rebuttal, pending = _attempt(stage, rebut)
            result = replace(result, prosecution_rebuttal=rebuttal)

            if pending:
                stage = "defense_response"

                def respond():
                    final = generate_followup(
                        evidence, result.prosecution, first, rebuttal=rebuttal,
                        pending=pending, text_generator=text_generator,
                    )
                    unanswered = validate_final_response(final, pending, evidence)
                    return final, final, {"unanswered": sorted(unanswered)}

                final = _attempt(stage, respond)
                result = replace(result, defense_response=final, stop_reason="max_rounds_reached")
            else:
                result = replace(result, stop_reason="no_pending_objections")
            result = replace(result, rounds_completed=2)
        except TURN_ERRORS as error:
            # Never include provider messages or a rejected answer in the analyst's result.
            trace.update(level="ERROR", status_message=f"{stage}: {type(error).__name__}")
            result = replace(result, stop_reason="error", failed_stage=stage)

        trace.update(metadata={
            "rounds_completed": result.rounds_completed,
            "stop_reason": result.stop_reason,
            "failed_stage": result.failed_stage,
        })
        return result


@dataclass(frozen=True)
class MediatedDebateResult:
    """An incomplete debate has no automatic assessment."""

    debate: DebateResult
    mediation: MediatorResolution | None


def run_mediated_debate(
    context: CaseContext, *, text_generator: TextGenerator | None = None
) -> MediatedDebateResult:
    """Pass the full, validated exchange to the existing mediator.

    A failed or rejected assessment is tried once more. If that also fails, keep
    the valid debate, mark failed_stage="mediator" and return no assessment.
    """
    debate = run_debate(context, text_generator=text_generator)
    if debate.stop_reason == "error":
        return MediatedDebateResult(debate, None)
    context = debate.context or context

    # The retry is told why the previous answer was rejected. Sent unchanged, the
    # same prompt gave the same mistake twice in test run 4208632 v2.
    rejected: list[str] = []

    def mediate():
        note = rejected[-1] if rejected else None
        try:
            mediation = create_mediator_resolution(
                context, debate, text_generator=text_generator, rejected=note
            )
            validate_mediation(
                mediation, debate.prosecution, debate.defense, debate.defense_reply,
                context.evidence,
            )
        except ValueError as error:
            rejected.append(str(error))
            raise
        # Its model-call step already records the answer, as before.
        return mediation, None, {"retry_note": note} if note else {}

    try:
        # Same rule as the debate turns: one more attempt, and never pass provider
        # messages or a rejected answer to the analyst. The trace records the error.
        return MediatedDebateResult(debate, _attempt("mediator", mediate))
    except TURN_ERRORS:
        return MediatedDebateResult(replace(debate, failed_stage="mediator"), None)
