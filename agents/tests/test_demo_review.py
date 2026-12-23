"""The demo review must keep passing the same checks as a real review."""

import unittest

from agents.demo_review import DEMO_NOTE, demo_text_generator
from agents.orchestrator import run_mediated_debate
from agents.reference_cases import build_reference_context


class DemoReviewTests(unittest.TestCase):
    def test_demo_review_completes_every_round(self):
        context = build_reference_context("01_concentrated_transfers")

        result = run_mediated_debate(context, text_generator=demo_text_generator())

        debate = result.debate
        self.assertIsNone(debate.failed_stage)
        self.assertEqual(len(debate.prosecution.findings), 2)
        self.assertEqual(len(debate.defense_reply.replies), 2)
        self.assertEqual(len(debate.prosecution_rebuttal.replies), 2)
        self.assertEqual(len(debate.defense_response.replies), 1)
        self.assertEqual([f.prosecution_finding for f in result.mediation.findings], [1, 2])
        # Every claim says it is demo text, so it cannot pass for a real analysis.
        self.assertTrue(all(DEMO_NOTE in f.claim for f in debate.prosecution.findings))


if __name__ == "__main__":
    unittest.main()
