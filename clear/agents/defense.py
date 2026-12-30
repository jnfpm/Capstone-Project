"""Write the defense's report, and its first reply to the prosecution in the debate."""

from clear.case_context import CaseContext, require_flagged_alert
from clear.contracts import AgentReport, DefenseReply
from clear.llm import TextGenerator, generate_defense_reply, generate_report
from clear.tools.investigation_tools import Investigation


def create_report(
    context: CaseContext,
    *,
    text_generator: TextGenerator | None = None,
    investigation: Investigation | None = None,
) -> AgentReport:
    """Investigate a flagged alert and look for doubts and other explanations."""
    require_flagged_alert(context, "defense")
    # In a real review, the defense looks for its own evidence with the tools.
    # Tests pass in a fake model and all the evidence up front, so they skip that step.
    evidence = context.evidence
    if text_generator is None:
        evidence = (investigation or Investigation(context)).gather("defense")
    return generate_report("defense", evidence, text_generator=text_generator)


def create_reply(
    context: CaseContext,
    prosecution: AgentReport,
    defense: AgentReport,
    *,
    text_generator: TextGenerator | None = None,
) -> DefenseReply:
    """Answer the prosecution's points, once both reports are written."""
    require_flagged_alert(context, "defense")
    # The two reports are opinions to discuss, not facts,
    # so we keep them separate from the case evidence.
    return generate_defense_reply(
        context.evidence, prosecution, defense, text_generator=text_generator
    )
