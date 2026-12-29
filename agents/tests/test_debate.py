"""Exercise debate decisions offline, starting with two valid reports."""

import json
import unittest
from unittest.mock import Mock, patch

from agents.case_context import CaseContext
from agents.contracts import AgentReport, Evidence, Finding
from agents.orchestrator import DebateResult, run_debate, run_mediated_debate


def turn(agent, *points, citation="tx"):
    # Each pair is an original finding number and the position taken on it.
    replies = [
        {"prosecution_finding": number, "position": position,
         "claim": f"Response to {number}", "evidence_ids": [citation]}
        for number, position in points
    ]
    return json.dumps({"agent": agent, "replies": replies})


class DebateTests(unittest.TestCase):
    def setUp(self):
        self.context = CaseContext("case", (
            Evidence("alert", "model_output", "model", "Model output alert: True"),
            Evidence("tx", "transaction", "tx", "Amount Paid: 100"),
            Evidence("other", "transaction", "tx", "Payment Format: ACH"),
        ))
        self.initial = DebateResult(
            AgentReport("prosecution", [Finding(f"Original {i}", ["tx"]) for i in (1, 2, 3)]),
            AgentReport("defense", [Finding("Independent view", ["tx"])]),
            self.context,
        )
        review = patch("agents.orchestrator.review_case", return_value=self.initial)
        review.start()
        self.addCleanup(review.stop)

    def test_all_nine_position_pairs(self):
        # Only these pairs need a final response. Prosecution always speaks.
        pending = {
            ("agree", "revise"), ("qualify", "revise"), ("disagree", "revise"),
            ("qualify", "maintain"), ("disagree", "maintain"),
        }
        for first in ("agree", "qualify", "disagree"):
            for second in ("maintain", "revise", "withdraw"):
                with self.subTest(first=first, second=second):
                    generate = Mock(side_effect=[
                        turn("defense", (2, first)),
                        turn("prosecution", (2, second)),
                        turn("defense", (2, "qualify")),
                    ])
                    result = run_debate(self.context, text_generator=generate)
                    needs_reply = (first, second) in pending
                    reason = "max_rounds_reached" if needs_reply else "no_pending_objections"
                    self.assertEqual(result.stop_reason, reason)
                    self.assertEqual(result.rounds_completed, 2)
                    self.assertEqual(generate.call_count, 3 if needs_reply else 2)
                    self.assertEqual(result.defense_response is not None, needs_reply)
                    self.assertIsNotNone(result.prosecution_rebuttal)

    def test_only_pending_threads_continue_but_all_evidence_stays_available(self):
        generate = Mock(side_effect=[
            turn("defense", (3, "qualify"), (1, "agree")),
            turn("prosecution", (3, "maintain")),
            turn("defense", (3, "disagree"), citation="other"),
        ])
        result = run_debate(self.context, text_generator=generate)
        self.assertEqual(result.defense_response.replies[0].evidence_ids, ["other"])
        self.assertEqual(result.prosecution, self.initial.prosecution)
        for index, expected in ((1, [1, 3]), (2, [3])):
            prompt = generate.call_args_list[index].args[1]
            self.assertIn("Payment Format: ACH", prompt)
            arguments = prompt.split("Arguments under discussion:\n")[1]
            threads = json.loads(arguments.split("\n\nOriginal evidence:")[0])
            self.assertEqual([t["prosecution_finding"] for t in threads], expected)
            self.assertEqual(threads[-1]["original"]["claim"], "Original 3")

    def test_invalid_first_reply_stops_before_prosecution(self):
        # Each turn is asked twice; the debate stops when both answers are rejected.
        for bad in (
            "bad json", turn("defense"), turn("defense", (True, "agree")),
            turn("defense", (1, "maintain")), turn("prosecution", (1, "agree")),
            turn("defense", (1, "agree"), (1, "qualify")),
            turn("defense", (1, "agree"), citation="made-up"),
        ):
            with self.subTest(bad=bad):
                generate = Mock(return_value=bad)
                result = run_debate(self.context, text_generator=generate)
                self.assertEqual(result.failed_stage, "defense_reply")
                self.assertIsNone(result.defense_reply)
                self.assertEqual(result.rounds_completed, 0)
                self.assertEqual(generate.call_count, 2)

    def test_prosecution_cannot_add_unmentioned_findings(self):
        # Skipping an objection is no longer a failure; answering an unmentioned finding still is.
        for points in ([(1, "revise"), (2, "maintain"), (3, "withdraw")],):
            with self.subTest(points=points):
                generate = Mock(side_effect=[
                    turn("defense", (1, "disagree"), (2, "qualify")),
                    turn("prosecution", *points),
                    turn("prosecution", *points),
                ])
                result = run_debate(self.context, text_generator=generate)
                self.assertEqual(result.failed_stage, "prosecution_rebuttal")
                self.assertIsNotNone(result.defense_reply)
                self.assertIsNone(result.prosecution_rebuttal)
                self.assertEqual(generate.call_count, 3)

    def test_rejected_turn_is_tried_once_more(self):
        # Validation run 3254461 v5: one made-up evidence key rejected the defense
        # reply and the debate stopped. A second attempt at each turn now continues it.
        made_up = turn("defense", (1, "qualify"), citation="made-up")
        for stage, answers in (
            ("defense_reply", [
                made_up,
                turn("defense", (1, "qualify")),
                turn("prosecution", (1, "maintain")),
                turn("defense", (1, "qualify")),
            ]),
            ("prosecution_rebuttal", [
                turn("defense", (1, "qualify")),
                turn("prosecution", (1, "maintain"), citation="made-up"),
                turn("prosecution", (1, "maintain")),
                turn("defense", (1, "qualify")),
            ]),
            ("defense_response", [
                turn("defense", (1, "qualify")),
                turn("prosecution", (1, "maintain")),
                made_up,
                turn("defense", (1, "qualify")),
            ]),
        ):
            with self.subTest(stage=stage):
                generate = Mock(side_effect=answers)
                result = run_debate(self.context, text_generator=generate)
                self.assertEqual(result.stop_reason, "max_rounds_reached")
                self.assertIsNone(result.failed_stage)
                self.assertEqual(result.rounds_completed, 2)
                self.assertEqual(generate.call_count, 4)
                # The second attempt gets the same prompt; the rejected answer is not shown.
                retried = [call.args for call in generate.call_args_list]
                self.assertEqual(len(set(retried)), 3)
                for turn_result in (result.defense_reply, result.prosecution_rebuttal,
                                    result.defense_response):
                    self.assertEqual(turn_result.replies[0].evidence_ids, ["tx"])

    @patch("agents.orchestrator.create_mediator_resolution")
    def test_retried_debate_reaches_the_mediator(self, mediate):
        generate = Mock(side_effect=[
            turn("defense", (1, "agree"), citation="made-up"),
            turn("defense", (1, "agree")),
            turn("prosecution", (1, "maintain")),
        ])
        with patch("agents.orchestrator.validate_mediation"):
            result = run_mediated_debate(self.context, text_generator=generate)
        self.assertEqual(result.debate.stop_reason, "no_pending_objections")
        mediate.assert_called_once()
        self.assertIs(result.mediation, mediate.return_value)

    def test_mediator_assesses_findings_the_defense_skipped(self):
        # Mediator plan, step 01: every original finding is assessed once, even if
        # Defense never discussed it. Validation run 3519372 v2 did this live:
        # Defense replied only to finding 1 of 3.
        def mediation(*numbers):
            return json.dumps({
                "agent": "mediator",
                "findings": [
                    {"prosecution_finding": number, "outcome": "supported",
                     "assessment": f"Finding {number} matches the record.",
                     "evidence_ids": ["tx"], "open_questions": []}
                    for number in numbers
                ],
                "open_questions": [],
                "summary": "The findings match the records. Nothing remains open.",
            })

        debate = [
            turn("defense", (1, "qualify")),
            turn("prosecution", (1, "maintain")),
            turn("defense", (1, "qualify")),
        ]
        # The first answer assesses only the discussed finding and is rejected; the
        # second assesses all three and is accepted.
        generate = Mock(side_effect=[*debate, mediation(1), mediation(1, 2, 3)])
        result = run_mediated_debate(self.context, text_generator=generate)

        self.assertEqual(result.debate.stop_reason, "max_rounds_reached")
        self.assertEqual([r.prosecution_finding for r in result.debate.defense_reply.replies], [1])
        self.assertIsNone(result.debate.failed_stage)
        self.assertEqual(
            [f.prosecution_finding for f in result.mediation.findings], [1, 2, 3]
        )
        self.assertEqual(generate.call_count, 5)
        # The mediator sees the undiscussed findings, not only the debated one.
        prompt = generate.call_args_list[3].args[1]
        arguments = prompt.split("Prosecution arguments (not evidence):\n")[1].split("\n\n")[0]
        self.assertEqual(
            [item["claim"] for item in json.loads(arguments)],
            ["Original 1", "Original 2", "Original 3"],
        )

    def test_unexpected_code_error_is_visible(self):
        # A bug in our code should not look like a rejected model response.
        generate = Mock(side_effect=AttributeError("missing attribute"))
        with self.assertRaises(AttributeError):
            run_debate(self.context, text_generator=generate)

    @patch("agents.orchestrator.create_mediator_resolution")
    def test_failed_final_turn_preserves_valid_work_without_mediation(self, mediate):
        # Skipping a pending point is no longer a failure; answering a closed one still is.
        for bad in (RuntimeError("provider unavailable"),
                    turn("defense", (2, "agree"), (3, "agree"), (1, "agree"))):
            with self.subTest(bad=bad):
                generate = Mock(side_effect=[
                    turn("defense", (1, "qualify"), (2, "qualify"), (3, "agree")),
                    turn("prosecution", (1, "maintain"), (2, "revise"), (3, "withdraw")),
                    bad,
                    bad,
                ])
                result = run_mediated_debate(self.context, text_generator=generate)
                self.assertEqual(result.debate.stop_reason, "error")
                self.assertEqual(result.debate.failed_stage, "defense_response")
                self.assertEqual(result.debate.rounds_completed, 1)
                self.assertIsNotNone(result.debate.prosecution_rebuttal)
                self.assertIsNone(result.debate.defense_response)
                self.assertIsNone(result.mediation)
                self.assertEqual(generate.call_count, 4)
                mediate.assert_not_called()
