"""The mediator's own checks, tested without calling a real model."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from clear.agents.chat_agent import ChatAgentError, ChatResult, execute_tool
from clear.agents.mediator import create_resolution
from clear.contracts import (
    AgentReport,
    DefenseReply,
    Evidence,
    Finding,
    ProsecutionRebuttal,
    ReplyFinding,
)
from clear.llm import _Citations
from clear.orchestrator import DebateResult
from clear.prompts import build_mediator_prompt
from clear.reference_cases import CASE_NAMES, build_reference_context
from clear.tools.mediator_tools import MEDIATOR_LOOKUPS, MediatorInvestigation


class MediatorToolTests(unittest.TestCase):
    def setUp(self):
        # Three transfers into bank-A:central, then one out of it (reference case 01).
        self.context = build_reference_context(CASE_NAMES[0])
        ids = [e.id for e in self.context.evidence]
        incoming = [i for i in ids if i.startswith("transaction-in-")]
        outgoing = [i for i in ids if i.startswith("transaction-out-")]
        score = next(i for i in ids if i.endswith("-score"))
        self.prosecution = AgentReport("prosecution", [
            Finding("Three transfers arrived and the money moved on.", [*incoming, *outgoing]),
            Finding("The model score is high.", [score]),
        ])
        self.defense = AgentReport("defense", [Finding("The score is only a signal.", [score])])
        reply = DefenseReply("defense", [
            ReplyFinding(1, "qualify", "The amounts are ordinary.", outgoing),
            ReplyFinding(2, "agree", "The score is high.", [score]),
        ])
        rebuttal = ProsecutionRebuttal("prosecution", [
            ReplyFinding(2, "maintain", "The score stays a signal.", [score]),
        ])
        self.debate = DebateResult(
            self.prosecution, self.defense, defense_reply=reply,
            prosecution_rebuttal=rebuttal, rounds_completed=2,
            stop_reason="no_pending_objections",
        )
        self.review = MediatorInvestigation(self.context, self.debate)
        self.tools = self.review.tools()

    def call(self, name, arguments):
        return execute_tool(name, arguments, self.tools)

    def test_labels_are_the_ones_the_assessment_prompt_uses(self):
        self.assertEqual(
            self.review.labels, _Citations(self.context.evidence, compact=True).encode
        )

    def test_transfers_come_in_time_order_with_gaps_and_links(self):
        # Given out of order, and one without the 'transaction ' prefix.
        result = self.call("compare_transactions", {"references": [
            "transaction out-1-f44c30d0", "in-1-16e990e6", "transaction in-3-0b698730",
        ]})
        order = [row["reference"] for row in result["in_time_order"]]
        self.assertEqual(order, [
            "transaction in-1-16e990e6", "transaction in-3-0b698730",
            "transaction out-1-f44c30d0",
        ])
        self.assertEqual([step["gap"] for step in result["steps"]], ["10 min", "5 min"])
        # bank-A:central received in-3 and then sent out-1.
        self.assertNotIn("link", result["steps"][0])
        self.assertIn("bank-A:central received", result["steps"][1]["link"])
        self.assertTrue(result["same_payment_currency"])
        first = result["in_time_order"][0]
        self.assertEqual(first["amount_paid"], "5000 USD")
        self.assertEqual(first["sender"], "bank-A:source-1")
        self.assertRegex(first["evidence_ids"]["Timestamp"], r"^E\d+$")

    def test_different_currencies_are_not_directly_comparable(self):
        euro = Evidence("transaction-x-currency", "transaction", "transaction x",
                        "Payment Currency: Euro")
        when = Evidence("transaction-x-time", "transaction", "transaction x",
                        "Timestamp: 2022-09-09 10:15:00")
        context = replace(self.context, evidence=(*self.context.evidence, euro, when))
        review = MediatorInvestigation(context, self.debate)
        result = execute_tool("compare_transactions",
                              {"references": ["transaction x", "transaction in-1-16e990e6"]},
                              review.tools())
        self.assertFalse(result["same_payment_currency"])
        self.assertIn("not directly comparable", result["note"])
        self.assertEqual(result["steps"][0]["gap"], "1 day 15 min")

    def test_bad_transfer_requests_are_returned_as_errors(self):
        for arguments in ({}, {"references": ["transaction in-1-16e990e6"]},
                          {"references": ["a", "b", "c", "d", "e", "f", "g"]},
                          {"references": "transaction in-1-16e990e6"}):
            with self.subTest(arguments=arguments):
                self.assertIn("error", self.call("compare_transactions", arguments))
        unknown = self.call("compare_transactions",
                            {"references": ["transaction in-1-16e990e6", "invented"]})
        self.assertIn("Unknown transfer references: invented", unknown["error"])

    def test_debate_point_shows_every_turn_and_what_stayed_open(self):
        point = self.call("get_debate_point", {"finding": 1})
        self.assertEqual(point["claim"], "Three transfers arrived and the money moved on.")
        self.assertEqual(point["turns"][0]["position"], "qualify")
        self.assertIsNone(point["turns"][1]["reply"])
        self.assertTrue(point["objection_not_rebutted"])
        self.assertFalse(point["still_open_after_rebuttal"])
        self.assertIn("Prosecution did not reply to the objection", point["debate"])
        for number in (0, 3, "1", True):
            with self.subTest(number=number):
                self.assertIn("error", self.call("get_debate_point", {"finding": number}))

    def test_evidence_is_read_in_full_and_missing_ids_are_named(self):
        result = self.call("get_evidence", {"ids": ["E1", "E999"]})
        self.assertEqual(result["evidence"][0]["description"], self.context.evidence[0].description)
        self.assertEqual(result["missing"], ["E999"])
        self.assertIn("error", self.call("get_evidence", {"ids": []}))

    def test_the_mediator_has_a_lookup_limit(self):
        for _ in range(MEDIATOR_LOOKUPS):
            self.assertNotIn("error", self.call("get_evidence", {"ids": ["E1"]}))
        self.assertIn("limit reached", self.call("get_evidence", {"ids": ["E1"]})["error"])

    def test_the_checks_run_once_and_reach_only_the_assessment(self):
        prompts = []

        def loop(messages, tools, system_prompt, **kwargs):
            # The mediator chooses one comparison, like the model would.
            execute_tool("compare_transactions", {"references": [
                "transaction in-1-16e990e6", "transaction out-1-f44c30d0"]}, tools)
            return ChatResult("Checks complete.", ("compare_transactions",),
                              ('compare_transactions({...}) -> ok',))

        def answer(system, prompt, **kwargs):
            prompts.append(prompt)
            raise ValueError("rejected, so the mediator is asked again")

        with (
            patch("clear.tools.mediator_tools.run_tool_loop", side_effect=loop) as run,
            patch("clear.llm._generate_text", side_effect=answer),
        ):
            for _ in range(2):
                with self.assertRaises(ValueError):
                    create_resolution(self.context, self.debate, investigation=self.review)
        run.assert_called_once()
        self.assertEqual(len(prompts), 2)
        for prompt in prompts:
            self.assertIn("Your checks before this step", prompt)
            self.assertIn('"gap": "15 min"', prompt)
        # The first investigation request lists the findings and the transfers it can compare.
        request = json.loads(run.call_args.args[0][0]["content"])
        self.assertEqual(len(request["prosecution_findings"]), 2)
        self.assertIn("transaction out-1-f44c30d0", request["transfer_references"])

    def test_failed_checks_leave_the_assessment_to_go_ahead(self):
        with patch("clear.tools.mediator_tools.run_tool_loop",
                   side_effect=ChatAgentError("provider down")):
            checks = self.review.gather().checks()
        self.assertEqual(checks["lookups"], [])
        self.assertIn("stopped early", checks["unavailable"])

    def test_without_checks_the_assessment_prompt_is_unchanged(self):
        reply = self.debate.defense_reply
        plain = build_mediator_prompt(self.prosecution, self.defense, reply, "[]")
        self.assertNotIn("Your checks", plain)
        self.assertEqual(plain, build_mediator_prompt(
            self.prosecution, self.defense, reply, "[]", checks=None))


if __name__ == "__main__":
    unittest.main()
