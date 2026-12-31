"""The mediator: it checks the debate with its own tools, then assesses every finding."""

from __future__ import annotations

from typing import TYPE_CHECKING

from clear.case_context import CaseContext
from clear.contracts import MediatorResolution
from clear.llm import TextGenerator, generate_mediator_resolution
from clear.tools.mediator_tools import MediatorInvestigation

if TYPE_CHECKING:
    from clear.orchestrator import DebateResult


def create_resolution(
    context: CaseContext,
    debate: DebateResult,
    *,
    text_generator: TextGenerator | None = None,
    rejected: str | None = None,
    investigation: MediatorInvestigation | None = None,
) -> MediatorResolution:
    """Assess debate conclusions without treating either side as evidence."""
    if (
        debate.rounds_completed != 2 or debate.defense_reply is None
        or debate.prosecution_rebuttal is None
        or debate.stop_reason not in {"max_rounds_reached", "no_pending_objections"}
        or (debate.stop_reason == "max_rounds_reached") != (debate.defense_response is not None)
    ):
        raise ValueError("An incomplete debate cannot be mediated.")
    # In a real review the mediator first checks the debate with its tools. 
    # The checks run once: on a second attempt the same investigation is passed in and keeps its results.
    # Tests pass in a fake model, so they skip that step, like prosecution and defense.
    checks = None
    if text_generator is None:
        checks = (investigation or MediatorInvestigation(context, debate)).gather().checks()
    return generate_mediator_resolution(
        context.evidence,
        debate.prosecution,
        debate.defense,
        debate.defense_reply,
        rebuttal=debate.prosecution_rebuttal,
        response=debate.defense_response,
        stop_reason=debate.stop_reason,
        text_generator=text_generator,
        rejected=rejected,
        checks=checks,
    )
