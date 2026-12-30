"""Run the debate: who speaks, in what order, and what happens when a turn fails.

The order is fixed here, in code. The agents write the arguments, but they don't decide who
speaks next or when the debate ends.
"""

from dataclasses import asdict, dataclass, replace

from anthropic import APIError as AnthropicAPIError
from google.genai.errors import APIError as GoogleAPIError
from httpx import TransportError

from clear import tracing
from clear.agents.defense import create_reply as create_defense_reply
from clear.agents.defense import create_report as create_defense_report
from clear.agents.mediator import create_resolution as create_mediator_resolution
from clear.agents.prosecution import create_report as create_prosecution_report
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
from clear.llm import TextGenerator, generate_followup
from clear.tools.investigation_tools import Investigation, combined_context
from clear.tools.mediator_tools import MediatorInvestigation

# Everything that can go wrong in a turn: the AI provider fails, the network fails, or the answer
# breaks our rules (ValueError). We expect these, so they don't crash the review.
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
    """The whole debate for one case: both reports, every turn that worked and how it ended."""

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
    """Get the two independent reports and check the evidence they cite."""
    # Both sides start from the same case, but each one investigates alone and doesn't see what
    # the other finds.
    first = Investigation(context)
    second = Investigation(context)
    # Prosecution goes first. Each report is written as a draft and then edited (see llm.py).
    with tracing.observation("prosecution report"):
        prosecution = create_prosecution_report(
            context, text_generator=text_generator, investigation=first
        )
    # Defense doesn't get the prosecution's report: we want its own opinion, not a reaction.
    with tracing.observation("defense report"):
        defense = create_defense_report(
            context, text_generator=text_generator, investigation=second
        )

    # From here on both sides share everything they found.
    shared = combined_context(context, first, second)
    evidence = shared.evidence
    # A report can only cite evidence its own side saw. In offline tests nobody investigates, so
    # we check against all the evidence instead.
    validate_report(prosecution, first.seen if text_generator is None else evidence)
    validate_report(defense, second.seen if text_generator is None else evidence)
    # We stop at the two reports. The debate has its own function, so nobody pays for one by
    # accident.
    return DebateResult(prosecution, defense, shared)


# Every turn gets a second chance. In one of our test runs (3254461 v5) the defense made 65
# citations and only one didn't exist, but that was enough to stop the whole debate. Mistakes like
# that change from one call to the next, so it's worth asking again.
TURN_ATTEMPTS = 2


def _attempt(stage, step):
    """Run one turn, and try again if it fails.

    step() is the turn itself: it asks the model, checks the answer and returns three things:
    the result, what to show in the trace (or None) and extra details for the trace.
    """
    for attempt in range(1, TURN_ATTEMPTS + 1):
        try:
            # Each attempt has its own step in the trace, so we can see what failed and why.
            with tracing.observation(stage, metadata={"attempt": attempt}) as span:
                value, output, metadata = step()
                if output is not None:
                    span.update(output=asdict(output))
                span.update(metadata={"attempt": attempt, **metadata})
                return value
        except TURN_ERRORS:
            # Out of attempts: pass the error on, and whoever called us decides what to do.
            if attempt == TURN_ATTEMPTS:
                raise


def run_debate(
    context: CaseContext, *, text_generator: TextGenerator | None = None
) -> DebateResult:
    """Run the two rounds of debate, after the two reports are written and checked.

    If a turn fails twice, the debate stops there, but every turn that worked is kept.
    """
    result = review_case(context, text_generator=text_generator)
    context = result.context or context
    evidence = context.evidence
    with tracing.observation("debate") as trace:
        # We save each turn only after checking it. If a later one fails, we keep what we have,
        # and stage tells us where it stopped.
        stage = "defense_reply"
        try:
            # Round 1: Defense replies to the prosecution's points.
            def reply():
                first = create_defense_reply(
                    context, result.prosecution, result.defense, text_generator=text_generator
                )
                validate_reply(first, result.prosecution, evidence)
                return first, first, {}

            first = _attempt(stage, reply)
            result = replace(result, defense_reply=first, rounds_completed=1)

            # Round 2: Prosecution answers back. It always gets this turn, even if Defense agreed
            # with everything.
            stage = "prosecution_rebuttal"

            def rebut():
                rebuttal = generate_followup(
                    evidence, result.prosecution, first, text_generator=text_generator
                )
                # Which points are still open? The code decides this, not the model.
                pending = pending_findings(first, rebuttal, evidence)
                return (rebuttal, pending), rebuttal, {
                    "pending": sorted(pending),
                    "unrebutted": sorted(unrebutted_objections(first, rebuttal)),
                }

            rebuttal, pending = _attempt(stage, rebut)
            result = replace(result, prosecution_rebuttal=rebuttal)

            # Defense only speaks again if something is still open, and only about those points.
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
            # The analyst sees where the debate stopped, but never the provider's message or the
            # answer we rejected.
            trace.update(level="ERROR", status_message=f"{stage}: {type(error).__name__}")
            result = replace(result, stop_reason="error", failed_stage=stage)

        # Leave a summary of how it ended in the trace.
        trace.update(metadata={
            "rounds_completed": result.rounds_completed,
            "stop_reason": result.stop_reason,
            "failed_stage": result.failed_stage,
        })
        return result


@dataclass(frozen=True)
class MediatedDebateResult:
    """The debate and the mediator's assessment, which is None if either of them failed."""

    debate: DebateResult
    mediation: MediatorResolution | None


def run_mediated_debate(
    context: CaseContext, *, text_generator: TextGenerator | None = None
) -> MediatedDebateResult:
    """Run the debate and then ask the mediator to assess it.

    If the mediator fails twice, the analyst still gets the debate, without an assessment and
    with failed_stage="mediator".
    """
    debate = run_debate(context, text_generator=text_generator)
    # The mediator can't assess a debate that didn't finish.
    if debate.stop_reason == "error":
        return MediatedDebateResult(debate, None)
    context = debate.context or context

    # On the second attempt, we tell the mediator why its first answer was rejected. When we just
    # asked again, it made the same mistake twice (test run 4208632 v2).
    rejected: list[str] = []
    # The mediator checks the debate once. A second attempt reuses those checks.
    investigation = MediatorInvestigation(context, debate)

    def mediate():
        note = rejected[-1] if rejected else None
        try:
            mediation = create_mediator_resolution(
                context, debate, text_generator=text_generator, rejected=note,
                investigation=investigation,
            )
            validate_mediation(
                mediation, debate.prosecution, debate.defense, debate.defense_reply,
                context.evidence,
            )
        except ValueError as error:
            # Remember what was wrong, so the next attempt can fix it.
            rejected.append(str(error))
            raise
        # The answer is already in the trace, recorded by the model call, so we don't add it again.
        return mediation, None, {"retry_note": note} if note else {}

    try:
        # The mediator gets two attempts, like everyone else.
        return MediatedDebateResult(debate, _attempt("mediator", mediate))
    except TURN_ERRORS:
        # The debate is still useful without the assessment, so we return it. The error itself
        # stays in the trace.
        return MediatedDebateResult(replace(debate, failed_stage="mediator"), None)
