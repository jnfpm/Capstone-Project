"""Create an evidence-based synthesis after the bounded debate."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agents.case_context import CaseContext
from agents.contracts import MediatorResolution
from agents.llm import TextGenerator, generate_mediator_resolution

if TYPE_CHECKING:
    from agents.orchestrator import DebateResult


def create_resolution(
    context: CaseContext,
    debate: DebateResult,
    *,
    text_generator: TextGenerator | None = None,
    rejected: str | None = None,
) -> MediatorResolution:
    """Assess debate conclusions without treating either side as evidence."""
    if (
        debate.rounds_completed != 2 or debate.defense_reply is None
        or debate.prosecution_rebuttal is None
        or debate.stop_reason not in {"max_rounds_reached", "no_pending_objections"}
        or (debate.stop_reason == "max_rounds_reached") != (debate.defense_response is not None)
    ):
        raise ValueError("An incomplete debate cannot be mediated.")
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
    )
