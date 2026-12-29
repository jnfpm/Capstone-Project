"""Offline tests for the chat assistant's application tools."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from agents import chat_tools
from agents.case_context import CaseContext
from agents.chat_agent import execute_tool
from agents.chat_tools import make_chat_tools
from agents.contracts import AgentReport, Evidence, Finding, MediatorFinding, MediatorResolution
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


def _fake_review(row_id=11, *, complete=True):
    """A finished mediated review, or one whose debate stopped before the mediator."""
    finding = Finding(claim="A test claim.", evidence_ids=["alert-11-amount"])
    mediation = MediatorResolution(
        "mediator",
        [MediatorFinding(1, "supported", "Recorded.", ["alert-11-amount"], [])],
        summary="The claim matches the record. Nothing remains open.",
    )
    return AlertReview(
        alert_id=str(row_id),
        score=0.9,
        reasons=("cross_border=1",),
        debate=DebateResult(
            prosecution=AgentReport(agent="prosecution", findings=[finding]),
            defense=AgentReport(agent="defense", findings=[finding]),
            rounds_completed=2 if complete else 0,
            stop_reason="no_pending_objections" if complete else "error",
            failed_stage=None if complete else "defense_reply",
        ),
        mediation=mediation if complete else None,
    )


class _TempDecisionStore(unittest.TestCase):
    """Give each test empty caches and its own decision database."""

    def setUp(self):
        chat_tools._CASE_CACHE.clear()
        chat_tools._REVIEW_CACHE.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "decisions.sqlite3"
        self.store = ParquetStore(files=(), decisions_path=db_path)
        self.tools = make_chat_tools(self.store)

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

    def test_complete_review_says_so(self):
        with patch("agents.service.review_alert", return_value=_fake_review()):
            result = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertTrue(result["review_complete"])
        self.assertIsNone(result["incomplete_note"])
        self.assertEqual(result["mediation_summary"], "The claim matches the record. Nothing remains open.")

    def test_incomplete_review_is_flagged_and_not_cached(self):
        # The debate stopped, so there is no mediator assessment. The chat must be
        # told, and asking again must run the review again instead of reusing it.
        with patch(
            "agents.service.review_alert",
            side_effect=[_fake_review(complete=False), _fake_review()],
        ) as review:
            incomplete = execute_tool("review_alert", {"row_id": 11}, self.tools)
            retried = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertFalse(incomplete["review_complete"])
        self.assertEqual(incomplete["failed_stage"], "defense_reply")
        self.assertEqual(incomplete["stop_reason"], "error")
        self.assertEqual(incomplete["mediation"], [])
        self.assertIn("no mediator assessment", incomplete["incomplete_note"])
        # The valid independent reports are still shown.
        self.assertEqual(len(incomplete["prosecution"]), 1)
        self.assertEqual(review.call_count, 2)
        self.assertFalse(retried["from_cache"])
        self.assertTrue(retried["review_complete"])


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


if __name__ == "__main__":
    unittest.main()
