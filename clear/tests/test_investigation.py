"""Exercise the real investigation loop without sending requests to a provider."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from anthropic.types import TextBlock, ToolUseBlock

from clear import config
from clear.case_data import OUTPUT_COLUMNS, load_older_history
from clear.agents.chat_agent import execute_tool
from clear.contracts import Evidence
from clear.tools.investigation_tools import Investigation, combined_context
from clear.orchestrator import run_mediated_debate
from clear.agents.prosecution import create_report
from clear.reference_cases import CASE_NAMES, build_reference_context
from clear.store import ParquetStore


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        self.case = build_reference_context(CASE_NAMES[0])
        self.extra = Evidence("older-1", "transaction", "older transfer", "Amount Paid: 27")

    def test_investigation_cache_can_be_switched_off(self):
        for enabled in (True, False):
            with (
                self.subTest(enabled=enabled),
                patch.multiple(config, PROVIDER="anthropic", API_KEY="fake", PROMPT_CACHING=enabled),
                patch("anthropic.Anthropic") as client,
            ):
                send = client.return_value.messages.create
                send.return_value = SimpleNamespace(
                    content=[TextBlock(type="text", text="Done")], stop_reason="end_turn"
                )
                Investigation(self.case).gather("defense")
                if enabled:
                    self.assertEqual(send.call_args.kwargs["cache_control"],
                                     {"type": "ephemeral", "ttl": "5m"})
                else:
                    self.assertNotIn("cache_control", send.call_args.kwargs)

    def test_only_allowed_records_are_visible(self):
        for name in CASE_NAMES:
            case = build_reference_context(name)
            review = Investigation(case)
            tools = review.tools()
            self.assertFalse(any(e.source == "transaction" for e in review.seen))
            for tool in ("review_alert", "record_analyst_decision", "get_extended_history"):
                self.assertIn("error", execute_tool(tool, {}, tools))
            for tool in (
                "get_alert_details",
                "get_model_explanation",
                "get_transaction_history",
                "get_regulations",
            ):
                self.assertIn("evidence", execute_tool(tool, {}, tools))
            self.assertEqual(set(review.seen), set(case.evidence))

    def test_compact_tool_results_keep_every_fact_and_label_stable(self):
        review = Investigation(self.case)
        tools = review.tools()
        first = execute_tool("get_transaction_history", {}, tools)
        execute_tool("get_model_explanation", {}, tools)
        self.assertEqual(first, execute_tool("get_transaction_history", {}, tools))
        # A short label must still point to the exact transfer and field.
        restored = []
        for record in first["evidence"]:
            for label, description in record["facts"].items():
                fact = review.seen[int(label[1:]) - 1]
                self.assertEqual(record["reference"], fact.reference)
                self.assertEqual(record["source"], fact.source)
                self.assertEqual(description, fact.description)
                restored.append(fact.id)
        self.assertTrue(restored)
        self.assertEqual(restored, review.calls[0]["ids"])

    def test_no_arbitrary_query_parameters_or_unbounded_calls(self):
        tools = Investigation(self.case).tools()
        for name, args in [
            ("get_extended_history", {"account": "third-party"}),
            ("search_regulations", {"query": "risk", "case_date": "2029-01-01"}),
        ]:
            self.assertIn("error", execute_tool(name, args, tools))
        for _ in range(6):
            self.assertIn("evidence", execute_tool("get_alert_details", {}, tools))
        self.assertIn("limit", execute_tool("get_regulations", {}, tools)["error"])

    def test_legal_search_is_dated_and_deduplicated(self):
        review = Investigation(self.case)
        result = execute_tool(
            "search_regulations", {"query": "report suspicion FIU"}, review.tools()
        )
        self.assertTrue(result["evidence"])
        for item in result["evidence"]:
            self.assertEqual(item["source"], "regulation")
            self.assertNotIn("2024/1624", item["reference"])
        shared = combined_context(self.case, review, review)
        self.assertEqual(len(shared.evidence), len({e.id for e in shared.evidence}))

    def test_unseen_original_id_is_rejected(self):
        hidden = next(e.id for e in self.case.evidence if e.source == "transaction")
        draft = {"agent": "prosecution", "findings": [{"claim": "Claim", "evidence_ids": [hidden]}]}
        with (
            patch("clear.tools.investigation_tools.run_tool_loop"),
            patch("clear.llm._generate_text", return_value=json.dumps(draft)),
        ):
            with self.assertRaisesRegex(ValueError, "unknown evidence"):
                create_report(self.case)

    def test_new_evidence_is_private_until_the_reply_and_mediation(self):
        case = replace(self.case, older_history=lambda: (self.extra,))
        initial = case.evidence[0]

        def request(name, arguments=None):
            block = ToolUseBlock(type="tool_use", id=name, name=name, input=arguments or {})
            return SimpleNamespace(content=[block], stop_reason="tool_use")

        done = SimpleNamespace(
            content=[TextBlock(type="text", text="Done")], stop_reason="end_turn"
        )
        # Prosecution expands history. Defense independently asks only for the score.
        choices = [
            request("get_transaction_history"),
            request("get_extended_history"),
            done,
            request("get_model_explanation"),
            done,
            # Before its assessment, the mediator rereads the debated finding.
            request("get_debate_point", {"finding": 1}),
            done,
        ]
        prompts = []
        texts = []

        def write(system, prompt, **kwargs):
            texts.append(prompt)
            # Use only the labels visible in this call, just like the model.
            packet = json.loads(prompt.rsplit("\n", 1)[1])
            labels = {fact: key for record in packet for key, fact in record["facts"].items()}
            prompts.append(self.extra.description in labels)
            defense = len(prompts) in (3, 4)
            ids = [labels[initial.description if defense else self.extra.description]]
            if len(prompts) <= 4:
                return json.dumps(
                    {
                        "agent": "defense" if defense else "prosecution",
                        "findings": [
                            {"claim": "Check", "evidence_ids": ids}
                        ],
                    }
                )
            if 5 <= len(prompts) <= 7:
                rebuttal = len(prompts) == 6
                return json.dumps(
                    {
                        "agent": "prosecution" if rebuttal else "defense",
                        "replies": [
                            {
                                "prosecution_finding": 1,
                                "position": "revise" if rebuttal else "qualify",
                                "claim": "Check",
                                "evidence_ids": ids,
                            }
                        ],
                    }
                )
            return json.dumps(
                {
                    "agent": "mediator",
                    "findings": [
                        {
                            "prosecution_finding": 1,
                            "outcome": "supported",
                            "assessment": "Check",
                            "evidence_ids": ids,
                            "open_questions": [],
                        }
                    ],
                    "open_questions": [],
                    "summary": "The finding is checked. Nothing remains open.",
                }
            )

        with (
            patch.object(config, "PROVIDER", "anthropic"),
            patch.object(config, "PROMPT_CACHING", True),
            patch.object(config, "API_KEY", "fake"),
            patch("anthropic.Anthropic") as client,
            patch("clear.llm._generate_text", side_effect=write),
        ):
            client.return_value.messages.create.side_effect = choices
            result = run_mediated_debate(case)
            for call in client.return_value.messages.create.call_args_list:
                self.assertEqual(call.kwargs["cache_control"]["ttl"], "5m")
        self.assertEqual(prompts, [True, True, False, False, True, True, True, True])
        # Only the assessment prompt carries the mediator's own checks.
        self.assertNotIn("Your checks before this step", texts[-2])
        self.assertIn("Your checks before this step", texts[-1])
        self.assertIn('get_debate_point({\\"finding\\": 1}) -> ok', texts[-1])
        self.assertEqual(result.debate.prosecution.findings[0].evidence_ids, [self.extra.id])
        self.assertEqual(result.debate.defense.findings[0].evidence_ids, [initial.id])
        self.assertEqual(result.debate.defense_reply.replies[0].evidence_ids, [self.extra.id])
        self.assertEqual(result.debate.prosecution_rebuttal.replies[0].evidence_ids, [self.extra.id])
        self.assertEqual(result.debate.defense_response.replies[0].evidence_ids, [self.extra.id])
        self.assertEqual(result.mediation.findings[0].evidence_ids, [self.extra.id])
        self.assertIn(self.extra, result.debate.context.evidence)
        self.assertNotIn(self.extra, case.evidence)

    def test_older_history_boundaries_and_accounts(self):
        # The last 48 hours are already handled by the original case loader.
        when = pd.Timestamp("2022-09-08")
        rows = []
        for hours, account in [
            (169, "a"),
            (168, "a"),
            (49, "b"),
            (48, "a"),
            (0, "a"),
            (-1, "a"),
            (72, "c"),
        ]:
            row = dict.fromkeys(OUTPUT_COLUMNS, "unused")
            row.update(
                {
                    "Timestamp": when - pd.Timedelta(hours=hours),
                    "From Bank": 1,
                    "Account": account,
                    "To Bank": 2,
                    "Account.1": "other",
                    "Is Laundering": "hidden",
                    "Attempt ID": "hidden",
                }
            )
            rows.append(row)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "joined.parquet"
            pd.DataFrame(rows).to_parquet(path)
            facts = load_older_history(ParquetStore(files=[path]), "1", "1:a", "1:b", when)
        dates = [e.description for e in facts if e.description.startswith("Timestamp:")]
        self.assertEqual(
            dates, ["Timestamp: 2022-09-05 23:00:00", "Timestamp: 2022-09-01 00:00:00"]
        )
        self.assertNotIn("hidden", str(facts))
