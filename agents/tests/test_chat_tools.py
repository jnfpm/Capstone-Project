"""Offline tests for the chat assistant's application tools."""

import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from agents import chat_tools
from agents.case_context import CaseContext
from agents.chat_agent import execute_tool
from agents.chat_tools import make_chat_tools
from agents.contracts import (
    AgentReport,
    DefenseReply,
    Evidence,
    Finding,
    MediatorFinding,
    MediatorResolution,
    ProsecutionRebuttal,
    ReplyFinding,
)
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


def _fake_review(row_id=11, *, failed_stage=None, mediator_failed=False):
    """A mediated review that ended after the prosecution rebuttal, as the orchestrator returns it.
    With failed_stage, the debate stopped there: no mediation, as run_mediated_debate does."""
    finding = Finding(claim="A test claim.", evidence_ids=["alert-11-amount"])
    reply = DefenseReply(
        "defense", [ReplyFinding(1, "qualify", "Only one transfer.", ["alert-11-amount"])]
    )
    rebuttal = ProsecutionRebuttal(
        "prosecution", [ReplyFinding(1, "withdraw", "Agreed, too little.", ["reg-1"])]
    )
    context = _fake_case(row_id).context
    if failed_stage:
        debate = DebateResult(
            prosecution=AgentReport(agent="prosecution", findings=[finding]),
            defense=AgentReport(agent="defense", findings=[finding]),
            context=context,
            defense_reply=reply,
            rounds_completed=1,
            stop_reason="error",
            failed_stage=failed_stage,
        )
        mediation = None
    else:
        debate = DebateResult(
            prosecution=AgentReport(agent="prosecution", findings=[finding]),
            defense=AgentReport(agent="defense", findings=[finding]),
            context=context,
            defense_reply=reply,
            prosecution_rebuttal=rebuttal,
            rounds_completed=2,
            stop_reason="no_pending_objections",
        )
        mediation = None if mediator_failed else MediatorResolution(
            "mediator",
            [MediatorFinding(1, "not_supported", "One transfer.", ["alert-11-amount"], [])],
            open_questions=["Who owns the accounts?"],
            summary="The finding is not supported. Ownership remains open.",
        )
        if mediator_failed:  # the debate ended well, then the mediator failed twice
            debate = replace(debate, failed_stage="mediator")
    return AlertReview(
        alert_id=str(row_id),
        score=0.9,
        reasons=("cross_border=1",),
        debate=debate,
        defense_reply=reply,
        mediation=mediation,
    )


class _TempDecisionStore(unittest.TestCase):
    """Give each test an empty case cache and its own decision and review database."""

    def setUp(self):
        chat_tools._CASE_CACHE.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "decisions.sqlite3"
        self.store = ParquetStore(files=(), decisions_path=db_path, analyst_labels=("Alex", "Sam"))
        # Stands in for the app's session: a test changes self.analyst to switch analyst.
        self.analyst = "Alex"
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


class SavedReviewTests(_TempDecisionStore):
    def test_a_completed_review_is_saved_and_reused_without_model_calls(self):
        with patch("agents.service.review_alert", return_value=_fake_review()) as review:
            first = execute_tool("review_alert", {"row_id": 11}, self.tools)
            second = execute_tool("review_alert", {"row_id": 11}, self.tools)

        review.assert_called_once_with(11, store=self.store)
        self.assertTrue(first["complete"])
        self.assertFalse(first["from_saved_review"])
        self.assertTrue(second["from_saved_review"])
        self.assertEqual(first["mediation"], second["mediation"])

    def test_a_saved_review_outlives_a_restart(self):
        with patch("agents.service.review_alert", return_value=_fake_review()):
            execute_tool("review_alert", {"row_id": 11}, self.tools)
        chat_tools._CASE_CACHE.clear()
        restarted = make_chat_tools(self.store)  # a new tab, or the app after a reboot

        with patch("agents.service.review_alert") as review:
            again = execute_tool("review_alert", {"row_id": 11}, restarted)

        review.assert_not_called()
        self.assertTrue(again["from_saved_review"])

    def test_the_review_keeps_both_debate_rounds_and_what_they_cite(self):
        with patch("agents.service.review_alert", return_value=_fake_review()):
            result = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertEqual(result["defense_reply"][0]["position"], "qualify")
        self.assertEqual(result["prosecution_rebuttal"][0]["position"], "withdraw")
        self.assertEqual(result["defense_response"], [])  # skipped: nothing left pending
        self.assertEqual(result["stop_reason"], "no_pending_objections")
        self.assertEqual(result["rounds_completed"], 2)
        # reg-1 is cited only in the rebuttal, and must still reach the analyst.
        self.assertEqual(
            {item["id"] for item in result["cited_evidence"]}, {"alert-11-amount", "reg-1"}
        )
        self.assertEqual(result["provider"], chat_tools.config.PROVIDER)
        self.assertEqual(result["model"], chat_tools.config.MODEL)

    def test_an_incomplete_debate_is_marked_and_never_saved(self):
        with patch(
            "agents.service.review_alert",
            return_value=_fake_review(failed_stage="prosecution_rebuttal"),
        ) as review:
            first = execute_tool("review_alert", {"row_id": 11}, self.tools)
            second = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertFalse(first["complete"])
        self.assertIn("prosecution_rebuttal", first["warning"])
        self.assertEqual(first["mediation"], [])
        self.assertEqual(first["defense_reply"][0]["position"], "qualify")  # valid turns stay
        self.assertEqual(review.call_count, 2)  # nothing was saved, so it runs again
        self.assertFalse(second["from_saved_review"])
        self.assertIsNone(self.store.latest_review(11))

    def test_the_review_keeps_the_case_summary_and_case_questions(self):
        with patch("agents.service.review_alert", return_value=_fake_review()):
            result = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertEqual(
            result["mediation_summary"], "The finding is not supported. Ownership remains open."
        )
        self.assertEqual(result["mediation_open_questions"], ["Who owns the accounts?"])

    def test_a_mediator_that_failed_twice_is_marked_and_never_saved(self):
        # Test run 4208632 v2: the debate finished, but the mediator gave no assessment.
        with patch(
            "agents.service.review_alert", return_value=_fake_review(mediator_failed=True)
        ) as review:
            first = execute_tool("review_alert", {"row_id": 11}, self.tools)
            execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertFalse(first["complete"])
        self.assertIn("stopped at mediator", first["warning"])
        self.assertIsNone(first["mediation_summary"])
        self.assertEqual(review.call_count, 2)
        self.assertIsNone(self.store.latest_review(11))

    def test_the_case_page_does_not_keep_a_review_without_an_assessment(self):
        chat_tools._REVIEW_CACHE.clear()
        with patch(
            "agents.service.review_alert",
            side_effect=[_fake_review(mediator_failed=True), _fake_review()],
        ) as review:
            chat_tools.run_review(11, self.store)
            self.assertIsNone(chat_tools.saved_review(11))
            chat_tools.run_review(11, self.store)

        self.assertEqual(review.call_count, 2)
        self.assertIsNotNone(chat_tools.saved_review(11))

    def test_a_failed_review_is_not_saved(self):
        with patch(
            "agents.service.review_alert",
            side_effect=[ValueError("not an alert"), _fake_review()],
        ) as review:
            failed = execute_tool("review_alert", {"row_id": 11}, self.tools)
            retried = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertEqual(failed, {"error": "not an alert"})
        self.assertFalse(retried["from_saved_review"])
        self.assertEqual(review.call_count, 2)

    def test_a_review_that_cannot_be_saved_is_still_shown(self):
        with (
            patch("agents.service.review_alert", return_value=_fake_review()),
            patch.object(
                self.store, "add_review", side_effect=sqlite3.OperationalError("disk full")
            ),
        ):
            result = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertTrue(result["complete"])  # the paid model calls are not thrown away
        self.assertIn("could not be saved", result["warning"])


class GetReviewToolTests(_TempDecisionStore):
    def test_an_alert_never_reviewed_says_so_without_starting_a_review(self):
        with patch("agents.service.review_alert") as review:
            result = execute_tool("get_review", {"row_id": 11}, self.tools)

        review.assert_not_called()
        self.assertEqual(result["status"], "not_reviewed")

    def test_returns_the_saved_review(self):
        with patch("agents.service.review_alert", return_value=_fake_review()):
            done = execute_tool("review_alert", {"row_id": 11}, self.tools)

        result = execute_tool("get_review", {"row_id": 11}, self.tools)

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["review"]["mediation"], done["mediation"])
        self.assertEqual(result["review"]["reviewed_at"], done["reviewed_at"])

    def test_alert_details_say_when_a_review_is_saved(self):
        with patch("agents.service.build_alert_case", return_value=_fake_case()):
            before = execute_tool("get_alert_details", {"row_id": 11}, self.tools)
            with patch("agents.service.review_alert", return_value=_fake_review()):
                execute_tool("review_alert", {"row_id": 11}, self.tools)
            after = execute_tool("get_alert_details", {"row_id": 11}, self.tools)

        self.assertFalse(before["review_available"])
        self.assertTrue(after["review_available"])

    def test_invalid_row_id_returns_an_error_result(self):
        for row_id in ("11", True, None):
            with self.subTest(row_id=row_id):
                result = execute_tool("get_review", {"row_id": row_id}, self.tools)
                self.assertIn("error", result)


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
        self.analyst = "Sam"  # the same tools, another analyst signed in

        self.assertEqual(self.record()["decision"]["analyst"], "Sam")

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
