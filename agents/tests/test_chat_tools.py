"""Offline tests for the chat assistant's application tools."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from agents import chat_tools, config
from agents.case_context import CaseContext
from agents.chat_agent import execute_tool
from agents.chat_tools import make_chat_tools
from agents.contracts import AgentReport, Evidence, Finding
from agents.orchestrator import DebateResult
from agents.service import AlertCase, AlertReview
from agents.store import ParquetStore


def _fake_case(row_id=11):
    return AlertCase(
        alert_id=str(row_id),
        timestamp=pd.Timestamp("2022-09-01 10:00"),
        score=0.9,
        reasons=("cross_border=1",),
        context=CaseContext(
            alert_id=str(row_id),
            evidence=(
                Evidence("alert-11-amount", "transaction", "alert 11", "amount_usd: 200.0"),
                Evidence("reg-1", "regulation", "Directive 2015/849 Art. 33", "x" * 1000),
            ),
        ),
    )


def _fake_review(row_id=11):
    finding = Finding(claim="A test claim.", evidence_ids=["alert-11-amount"])
    return AlertReview(
        alert_id=str(row_id),
        score=0.9,
        reasons=("cross_border=1",),
        debate=DebateResult(
            prosecution=AgentReport(agent="prosecution", findings=[finding]),
            defense=AgentReport(agent="defense", findings=[finding]),
        ),
    )


class _TempDecisionStore(unittest.TestCase):
    """Give each test empty caches and its own decision database."""

    def setUp(self):
        chat_tools._CASE_CACHE.clear()
        chat_tools._REVIEW_CACHE.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "decisions.sqlite3"
        self.store = ParquetStore(files=(), decisions_path=db_path)
        # Stands in for the app's session: a test changes self.analyst to switch analyst.
        self.analyst = config.ANALYSTS[0]
        self.tools = make_chat_tools(self.store, lambda: self.analyst)

    def tearDown(self):
        self.temp_dir.cleanup()


class SearchRegulationsToolTests(unittest.TestCase):
    def setUp(self):
        self.tools = make_chat_tools(ParquetStore(files=()))  # the search reads no store data

    def test_returns_passages_from_local_corpus(self):
        result = execute_tool(
            "search_regulations",
            {"query": "suspicious transaction reporting", "case_date": "2022-09-01"},
            self.tools,
        )

        self.assertNotIn("error", result)
        self.assertEqual(result["case_date"], "2022-09-01")
        self.assertTrue(result["passages"])
        self.assertLessEqual(len(result["passages"]), 5)
        for passage in result["passages"]:
            self.assertTrue(passage["evidence_id"])
            self.assertTrue(passage["url"])

    def test_invalid_arguments_return_error_results(self):
        bad_arguments = (
            {"query": "   "},
            {"query": "reporting", "max_results": 0},
            {"query": "reporting", "max_results": True},
            {"query": "reporting", "case_date": "01/09/2022"},
        )
        for arguments in bad_arguments:
            with self.subTest(arguments=arguments):
                result = execute_tool("search_regulations", arguments, self.tools)
                self.assertIn("error", result)


class AlertDetailsToolTests(_TempDecisionStore):
    def test_returns_evidence_without_running_a_review(self):
        with (
            patch("agents.service.build_alert_case", return_value=_fake_case()) as build,
            patch("agents.service.review_alert") as review,
        ):
            result = execute_tool("get_alert_details", {"row_id": 11}, self.tools)
            execute_tool("get_alert_details", {"row_id": 11}, self.tools)

        review.assert_not_called()
        build.assert_called_once_with(11, store=self.store)  # The second call reuses the built case.
        self.assertEqual(result["score"], 0.9)
        self.assertEqual(result["model_reasons"], ["cross_border=1"])
        self.assertIsNone(result["current_decision"])
        self.assertFalse(result["review_available"])
        passage = result["evidence"][1]
        self.assertTrue(passage["truncated"])
        self.assertEqual(len(passage["description"]), chat_tools.MAX_PASSAGE_PREVIEW)

    def test_missing_data_returns_error_and_is_not_cached(self):
        with patch(
            "agents.service.build_alert_case", side_effect=FileNotFoundError("missing parquet")
        ) as build:
            first = execute_tool("get_alert_details", {"row_id": 11}, self.tools)
            execute_tool("get_alert_details", {"row_id": 11}, self.tools)

        self.assertEqual(first, {"error": "missing parquet"})
        self.assertEqual(build.call_count, 2)


class ReviewCacheTests(_TempDecisionStore):
    def test_second_review_of_same_alert_reuses_the_first(self):
        with patch("agents.service.review_alert", return_value=_fake_review()) as review:
            first = execute_tool("review_alert", {"row_id": 11}, self.tools)
            second = execute_tool("review_alert", {"row_id": 11}, self.tools)

        review.assert_called_once_with(11, store=self.store)
        self.assertFalse(first["from_cache"])
        self.assertTrue(second["from_cache"])
        self.assertEqual(first["prosecution"], second["prosecution"])

    def test_failed_review_is_not_cached(self):
        with patch(
            "agents.service.review_alert",
            side_effect=[ValueError("not an alert"), _fake_review()],
        ) as review:
            failed = execute_tool("review_alert", {"row_id": 11}, self.tools)
            retried = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertEqual(failed, {"error": "not an alert"})
        self.assertFalse(retried["from_cache"])
        self.assertEqual(review.call_count, 2)


class RecordDecisionToolTests(_TempDecisionStore):
    def test_records_a_first_decision(self):
        result = execute_tool(
            "record_analyst_decision",
            {"row_id": 11, "decision": "escalate", "note": "Repeated transfers."},
            self.tools,
        )

        self.assertEqual(result["status"], "recorded")
        self.assertEqual(result["decision"]["decision"], "escalate")
        self.assertIsNone(result["previous_decision"])

    def test_changing_a_decision_requires_confirmation(self):
        execute_tool("record_analyst_decision", {"row_id": 11, "decision": "escalate"}, self.tools)

        unconfirmed = execute_tool(
            "record_analyst_decision", {"row_id": 11, "decision": "dismiss"}, self.tools
        )
        self.assertEqual(unconfirmed["status"], "confirmation_required")
        self.assertEqual(unconfirmed["current_decision"]["decision"], "escalate")

        confirmed = execute_tool(
            "record_analyst_decision",
            {"row_id": 11, "decision": "dismiss", "confirm_change": True},
            self.tools,
        )
        self.assertEqual(confirmed["status"], "recorded")
        self.assertEqual(confirmed["previous_decision"]["decision"], "escalate")

        with patch("agents.service.build_alert_case", return_value=_fake_case()):
            details = execute_tool("get_alert_details", {"row_id": 11}, self.tools)
        self.assertEqual(details["current_decision"]["decision"], "dismiss")

    def test_invalid_arguments_return_error_results(self):
        bad_arguments = (
            {"row_id": "11", "decision": "escalate"},
            {"row_id": 11, "decision": "close"},
            {"row_id": 11, "decision": "escalate", "note": "x" * 2001},
            {"row_id": 11, "decision": "escalate", "confirm_change": "yes"},
        )
        for arguments in bad_arguments:
            with self.subTest(arguments=arguments):
                result = execute_tool("record_analyst_decision", arguments, self.tools)
                self.assertIn("error", result)


class DecisionAnalystTests(_TempDecisionStore):
    """The decision is saved under the signed-in analyst, never a name the model gives."""

    def record(self, **extra):
        return execute_tool(
            "record_analyst_decision",
            {"row_id": 11, "decision": "escalate", "confirm_change": True, **extra},
            self.tools,
        )

    def test_the_decision_is_saved_under_the_signed_in_analyst(self):
        result = self.record()

        self.assertEqual(result["decision"]["analyst"], self.analyst)
        self.assertEqual(self.store.latest_decision(11).analyst, self.analyst)

    def test_after_a_switch_the_next_decision_has_the_new_name(self):
        self.record()
        self.analyst = config.ANALYSTS[-1]  # the same tools, another analyst signed in

        self.assertEqual(self.record()["decision"]["analyst"], config.ANALYSTS[-1])

    def test_a_name_given_by_the_model_is_ignored(self):
        result = self.record(analyst="Someone Else")

        self.assertEqual(result["decision"]["analyst"], self.analyst)

    def test_without_a_signed_in_analyst_nothing_is_saved(self):
        self.analyst = None

        result = self.record()

        self.assertIn("No analyst is signed in", result["error"])
        self.assertIsNone(self.store.latest_decision(11))


if __name__ == "__main__":
    unittest.main()
