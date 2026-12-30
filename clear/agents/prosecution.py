"""Write the prosecution's report: the reasons this alert deserves a closer look.

The report has already been drafted, edited and checked by the time it leaves this file.
"""

from clear.case_context import CaseContext, require_flagged_alert
from clear.contracts import AgentReport
from clear.llm import TextGenerator, generate_report
from clear.tools.investigation_tools import Investigation


def create_report(
    context: CaseContext,
    *,
    text_generator: TextGenerator | None = None,
    investigation: Investigation | None = None,
) -> AgentReport:
    """Investigate a flagged alert and argue why it should be looked into."""
    require_flagged_alert(context, "prosecution")
    # In a real review, the prosecution looks for its own evidence with the tools.
    # Tests pass in a fake model and all the evidence up front, so they skip that step.
    evidence = context.evidence
    if text_generator is None:
        evidence = (investigation or Investigation(context)).gather("prosecution")
    return generate_report("prosecution", evidence, text_generator=text_generator)
