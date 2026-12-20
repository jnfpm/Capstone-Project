"""Exercise the full simulated prosecution-defense-mediator flow offline."""

import unittest

from agents.orchestrator import run_mediated_debate
from agents.reference_cases import build_reference_context
from agents.reference_cases.show_simulated_debate import (
    _legal_context,
    _simulated_generator,
)


class ReferenceCaseDebateTests(unittest.TestCase):
    def test_complete_mediated_conversation_runs_with_prewritten_responses(self):
        context, _, legal_ids = _legal_context(
            build_reference_context("01_concentrated_transfers")
        )
        simulated_generator = _simulated_generator(context, legal_ids)
        calls = []

        def recording_generator(system_prompt, user_prompt):
            calls.append(user_prompt)
            return simulated_generator(system_prompt, user_prompt)

        result = run_mediated_debate(context, text_generator=recording_generator)

        self.assertEqual(len(calls), 8)
        self.assertIn(result.debate.prosecution_rebuttal.replies[0].claim, calls[-1])
        self.assertIn(result.debate.defense_response.replies[0].claim, calls[-1])
        self.assertIn("Debate stop reason: max_rounds_reached", calls[-1])
        self.assertEqual(result.debate.stop_reason, "max_rounds_reached")
        self.assertEqual(result.debate.prosecution_rebuttal.replies[0].position, "revise")
        self.assertEqual(result.debate.defense_response.replies[0].position, "agree")
        self.assertEqual(len(result.debate.prosecution.findings), 1)
        self.assertEqual(len(result.debate.defense.findings), 1)
        self.assertEqual(len(result.debate.defense_reply.replies), 1)
        self.assertEqual(len(result.mediation.findings), 1)
        self.assertEqual(result.mediation.findings[0].outcome, "partially_supported")
        self.assertFalse(
            any(
                "Regulation (EU) 2024/1624" in item.reference
                for item in context.evidence
                if item.source == "regulation"
            )
        )


if __name__ == "__main__":
    unittest.main()
