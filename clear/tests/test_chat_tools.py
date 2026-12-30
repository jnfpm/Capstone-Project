"""Offline tests for the chat assistant's application tools."""

import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from clear.tools import chat_tools
from clear.case_context import CaseContext
from clear.agents.chat_agent import ToolExecutionError, execute_tool
from clear.tools.chat_tools import make_chat_tools
from clear.contracts import (
    AgentReport,
    DefenseReply,
    Evidence,
    Finding,
    MediatorFinding,
    MediatorResolution,
    ProsecutionRebuttal,
    ReplyFinding,
)
from clear.orchestrator import DebateResult
from clear.service import AlertCase, AlertReview
from clear.store import ParquetStore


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
            self.assertTrue(passage["evidence_ids"])
            self.assertTrue(passage["url"])
            self.assertTrue(passage["matched_paragraphs"])
            self.assertLessEqual(len(passage["text"]), chat_tools.MAX_ARTICLE_CHARS + 2)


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


def _hit(document_key, article, text, title="Act"):
    """A retriever passage, as search_regulations receives it."""
    from clear.regulation_retriever import RegulationPassage

    return RegulationPassage(
        evidence_id=f"reg-{document_key}-{text[:5]}", document_key=document_key, title=title,
        url="https://example.eu", article=article, version="v1", applies_from="2020",
        text=text, score=1,
    )


class WholeArticleTests(unittest.TestCase):
    """search_regulations widens each hit to its article (G3) and returns each article once (G4)."""

    DOCUMENTS = {
        "act": (
            ("Article 1", "Definitions"),
            ("Article 1", "For the purposes of this Directive, the following apply:"),
            ("Article 1", "(a) 'customer' means a person;"),
            ("Article 1", "(b) 'transfer' means a payment;"),
            ("Article 1", "SECTION 2"),
            ("Article 2", "Member States shall require reporting."),
            ("Article 1", "An annex that repeats the number."),
        ),
        "act_consolidated": (
            ("Article 2", "Member States shall require reporting."),
        ),
    }

    def articles(self, *hits):
        with patch.object(chat_tools, "_document_passages", lambda key: self.DOCUMENTS[key]):
            return chat_tools._whole_articles(hits)

    def test_a_list_item_comes_with_its_article_and_stops_at_the_next_heading(self):
        [entry] = self.articles(_hit("act", "Article 1", "(b) 'transfer' means a payment;"))

        self.assertEqual(entry["text"].splitlines(), [
            "Definitions",
            "For the purposes of this Directive, the following apply:",
            "(a) 'customer' means a person;",
            "(b) 'transfer' means a payment;",
        ])
        self.assertFalse(entry["shortened"])
        self.assertNotIn("annex", entry["text"])

    def test_two_hits_in_one_article_are_one_entry(self):
        entries = self.articles(_hit("act", "Article 1", "(a) 'customer' means a person;"),
                                _hit("act", "Article 1", "(b) 'transfer' means a payment;"))

        self.assertEqual(len(entries), 1)
        self.assertEqual(len(entries[0]["evidence_ids"]), 2)
        self.assertEqual(entries[0]["matched_paragraphs"], ["Article 1", "Article 1"])

    def test_the_same_article_in_another_version_is_shown_once(self):
        entries = self.articles(
            _hit("act", "Article 2", "Member States shall require reporting.", title="Act"),
            _hit("act_consolidated", "Article 2", "Member States shall require reporting.",
                 title="Act, consolidated"),
        )

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["also_in"], ["Act, consolidated"])

    def test_a_hit_that_cannot_be_found_is_returned_as_given(self):
        [entry] = self.articles(_hit("act", "Article 9", "Text not in the document."))

        self.assertEqual(entry["text"], "Text not in the document.")
        self.assertEqual(entry["article"], "Article 9")

    def test_a_long_article_keeps_its_opening_and_the_paragraphs_before_the_match(self):
        texts = ["Title", "Lead-in sentence:"] + [f"({n}) " + "x" * 600 for n in range(10)]
        with patch.object(chat_tools, "MAX_ARTICLE_CHARS", 1500):
            text, shortened = chat_tools._article_text(texts, 0, [6])

        self.assertTrue(shortened)
        self.assertLessEqual(len(text), 1502)
        self.assertTrue(text.startswith("Title"))
        self.assertIn("(4) ", text)  # the match (position 6)
        self.assertIn("(3) ", text)  # the paragraph just before it
        self.assertIn("Lead-in sentence:", text)
        self.assertNotIn("(5) ", text)  # no room left after the match
        self.assertIn("[…]", text)

    def test_amendment_markers_do_not_fill_a_shortened_article(self):
        texts = ["Title", "▼M1", "y" * 500, "▼B", "z" * 500, "▼M2", "match"]
        with patch.object(chat_tools, "MAX_ARTICLE_CHARS", 1020):
            text, shortened = chat_tools._article_text(texts, 0, [6])

        self.assertTrue(shortened)
        self.assertNotIn("▼", text)  # the markers were small enough to fit, but are skipped
        self.assertTrue(text.endswith("match"))

    def test_a_shortened_article_never_cuts_the_match(self):
        texts = ["Title"] + ["p" * 300 for _ in range(20)] + ["the matched paragraph"]
        with patch.object(chat_tools, "MAX_ARTICLE_CHARS", 1000):
            text, _ = chat_tools._article_text(texts, 0, [21])

        self.assertLessEqual(len(text), 1000)
        self.assertTrue(text.endswith("the matched paragraph"))


class AlertDetailsToolTests(_TempDecisionStore):
    def test_returns_evidence_without_running_a_review(self):
        with (
            patch("clear.service.build_alert_case", return_value=_fake_case()) as build,
            patch("clear.service.review_alert") as review,
        ):
            result = execute_tool("get_alert_details", {"row_id": 11}, self.tools)
            execute_tool("get_alert_details", {"row_id": 11}, self.tools)

        review.assert_not_called()
        build.assert_called_once_with(11, store=self.store)  # The second call reuses the built case.
        self.assertEqual(result["score"], 0.9)
        self.assertEqual(result["model_reasons"], ["cross_border=1"])
        self.assertEqual(list(result["reason_definitions"]), ["cross_border"])
        self.assertIsNone(result["current_decision"])
        self.assertFalse(result["saved_review"])
        passage = result["evidence"][1]
        self.assertTrue(passage["truncated"])
        self.assertEqual(len(passage["description"]), chat_tools.MAX_PASSAGE_PREVIEW)

    def test_missing_data_returns_error_and_is_not_cached(self):
        with patch(
            "clear.service.build_alert_case", side_effect=FileNotFoundError("missing parquet")
        ) as build:
            first = execute_tool("get_alert_details", {"row_id": 11}, self.tools)
            execute_tool("get_alert_details", {"row_id": 11}, self.tools)

        self.assertEqual(first, {"error": "missing parquet"})
        self.assertEqual(build.call_count, 2)


class SavedReviewTests(_TempDecisionStore):
    def test_a_completed_review_is_saved_and_reused_without_model_calls(self):
        with patch("clear.service.review_alert", return_value=_fake_review()) as review:
            first = execute_tool("review_alert", {"row_id": 11}, self.tools)
            second = execute_tool("review_alert", {"row_id": 11}, self.tools)

        review.assert_called_once_with(11, store=self.store)
        self.assertTrue(first["complete"])
        self.assertFalse(first["from_saved_review"])
        self.assertTrue(second["from_saved_review"])
        self.assertEqual(first["mediation"], second["mediation"])

    def test_a_saved_review_outlives_a_restart(self):
        with patch("clear.service.review_alert", return_value=_fake_review()):
            execute_tool("review_alert", {"row_id": 11}, self.tools)
        chat_tools._CASE_CACHE.clear()
        restarted = make_chat_tools(self.store)  # a new tab, or the app after a reboot

        with patch("clear.service.review_alert") as review:
            again = execute_tool("review_alert", {"row_id": 11}, restarted)

        review.assert_not_called()
        self.assertTrue(again["from_saved_review"])

    def test_the_review_keeps_both_debate_rounds_and_what_they_cite(self):
        with patch("clear.service.review_alert", return_value=_fake_review()):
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
            "clear.service.review_alert",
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
        with patch("clear.service.review_alert", return_value=_fake_review()):
            result = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertEqual(
            result["mediation_summary"], "The finding is not supported. Ownership remains open."
        )
        self.assertEqual(result["mediation_open_questions"], ["Who owns the accounts?"])

    def test_a_mediator_that_failed_twice_is_marked_and_never_saved(self):
        # Test run 4208632 v2: the debate finished, but the mediator gave no assessment.
        with patch(
            "clear.service.review_alert", return_value=_fake_review(mediator_failed=True)
        ) as review:
            first = execute_tool("review_alert", {"row_id": 11}, self.tools)
            execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertFalse(first["complete"])
        self.assertIn("stopped at mediator", first["warning"])
        self.assertIsNone(first["mediation_summary"])
        self.assertEqual(review.call_count, 2)
        self.assertIsNone(self.store.latest_review(11))

    def test_the_case_page_does_not_keep_a_review_without_an_assessment(self):
        with patch(
            "clear.service.review_alert",
            side_effect=[_fake_review(mediator_failed=True), _fake_review()],
        ) as review:
            first = chat_tools.run_review(11, self.store)
            self.assertFalse(first["complete"])
            self.assertEqual(first["failed_stage"], "mediator")
            self.assertIsNone(chat_tools.saved_review(11, self.store))
            chat_tools.run_review(11, self.store)

        self.assertEqual(review.call_count, 2)
        self.assertIsNotNone(chat_tools.saved_review(11, self.store))

    def test_a_case_page_review_is_saved_and_the_assistant_reads_it(self):
        with patch("clear.service.review_alert", return_value=_fake_review()) as review:
            from_case_page = chat_tools.run_review(11, self.store)
            from_assistant = execute_tool("review_alert", {"row_id": 11}, self.tools)
            again_on_case_page = chat_tools.run_review(11, self.store)

        self.assertTrue(from_case_page["complete"])
        self.assertFalse(from_case_page["from_saved_review"])
        self.assertTrue(from_assistant["from_saved_review"])  # no second set of model calls
        self.assertTrue(again_on_case_page["from_saved_review"])
        self.assertEqual(review.call_count, 1)
        self.assertEqual(self.store.latest_review(11)["row_id"], 11)

    def test_an_assistant_review_is_shown_on_the_case_page(self):
        with patch("clear.service.review_alert", return_value=_fake_review()):
            execute_tool("review_alert", {"row_id": 11}, self.tools)

        shown = chat_tools.saved_review(11, self.store)
        self.assertIsNotNone(shown)
        self.assertTrue(shown["complete"])

    def test_the_case_page_reports_an_unreadable_store(self):
        with (
            patch.object(
                self.store, "latest_review", side_effect=sqlite3.OperationalError("locked")
            ),
            self.assertRaises(ToolExecutionError),
        ):
            chat_tools.saved_review(11, self.store)

    def test_a_failed_review_is_not_saved(self):
        with patch(
            "clear.service.review_alert",
            side_effect=[ValueError("not an alert"), _fake_review()],
        ) as review:
            failed = execute_tool("review_alert", {"row_id": 11}, self.tools)
            retried = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertEqual(failed, {"error": "not an alert"})
        self.assertFalse(retried["from_saved_review"])
        self.assertEqual(review.call_count, 2)

    def test_a_review_that_cannot_be_saved_is_still_shown(self):
        with (
            patch("clear.service.review_alert", return_value=_fake_review()),
            patch.object(
                self.store, "add_review", side_effect=sqlite3.OperationalError("disk full")
            ),
        ):
            result = execute_tool("review_alert", {"row_id": 11}, self.tools)

        self.assertTrue(result["complete"])  # the paid model calls are not thrown away
        self.assertIn("could not be saved", result["warning"])


class GetReviewToolTests(_TempDecisionStore):
    def test_an_alert_never_reviewed_says_so_without_starting_a_review(self):
        with patch("clear.service.review_alert") as review:
            result = execute_tool("get_review", {"row_id": 11}, self.tools)

        review.assert_not_called()
        self.assertEqual(result["status"], "not_reviewed")

    def test_returns_the_saved_review(self):
        with patch("clear.service.review_alert", return_value=_fake_review()):
            done = execute_tool("review_alert", {"row_id": 11}, self.tools)

        result = execute_tool("get_review", {"row_id": 11}, self.tools)

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["review"]["mediation"], done["mediation"])
        self.assertEqual(result["review"]["reviewed_at"], done["reviewed_at"])

    def test_alert_details_say_when_a_review_is_saved(self):
        with patch("clear.service.build_alert_case", return_value=_fake_case()):
            before = execute_tool("get_alert_details", {"row_id": 11}, self.tools)
            with patch("clear.service.review_alert", return_value=_fake_review()):
                execute_tool("review_alert", {"row_id": 11}, self.tools)
            after = execute_tool("get_alert_details", {"row_id": 11}, self.tools)

        self.assertFalse(before["saved_review"])
        self.assertTrue(after["saved_review"])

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

        with patch("clear.service.build_alert_case", return_value=_fake_case()):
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


class ListAlertsToolTests(unittest.TestCase):
    """Sorting the saved test alerts by date, score or amount."""

    def setUp(self):
        self.tools = make_chat_tools(ParquetStore(files=()))  # list_alerts reads no store data

    def list_alerts(self, **arguments):
        result = execute_tool("list_alerts", arguments, self.tools)
        self.assertNotIn("error", result)
        return result

    def test_default_is_oldest_first_with_amounts(self):
        result = self.list_alerts(limit=4)

        times = [alert["timestamp"] for alert in result["alerts"]]
        self.assertEqual(times, sorted(times))
        self.assertEqual(result["sort_by"], "date")
        self.assertGreater(result["total_alerts"], 4)
        self.assertTrue(all(alert["amount_usd"] is not None for alert in result["alerts"]))

    def test_score_and_amount_default_to_highest_first(self):
        for sort_by, key in (("score", "score"), ("amount", "amount_usd")):
            with self.subTest(sort_by=sort_by):
                values = [a[key] for a in self.list_alerts(limit=5, sort_by=sort_by)["alerts"]]
                self.assertEqual(values, sorted(values, reverse=True))

    def test_order_overrides_the_default(self):
        values = [
            alert["amount_usd"]
            for alert in self.list_alerts(limit=5, sort_by="amount", order="asc")["alerts"]
        ]
        self.assertEqual(values, sorted(values))

    def test_invalid_arguments_return_error_results(self):
        for arguments in (
            {"limit": 0},
            {"limit": 21},
            {"limit": 3, "sort_by": "name"},
            {"limit": 3, "order": "up"},
        ):
            with self.subTest(arguments=arguments):
                self.assertIn("error", execute_tool("list_alerts", arguments, self.tools))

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



class ListMyDecisionsToolTests(_TempDecisionStore):
    """The signed-in analyst's decisions: each alert once, newest first."""

    def record(self, row_id, decision):
        execute_tool(
            "record_analyst_decision",
            {"row_id": row_id, "decision": decision, "confirm_change": True},
            self.tools,
        )

    def list_mine(self, **arguments):
        return execute_tool("list_my_decisions", arguments, self.tools)

    def test_no_decisions_yet(self):
        result = self.list_mine()

        self.assertEqual(result["total_alerts"], 0)
        self.assertEqual(result["decisions"], [])

    def test_each_alert_once_with_the_latest_decision_newest_first(self):
        self.record(11, "escalate")
        self.record(12, "dismiss")
        self.record(11, "needs_more_info")

        result = self.list_mine()

        self.assertEqual(result["analyst"], self.analyst)
        self.assertEqual(result["total_alerts"], 2)
        self.assertEqual(
            [(item["row_id"], item["decision"]) for item in result["decisions"]],
            [(11, "needs_more_info"), (12, "dismiss")],
        )
        self.assertTrue(all(item["is_current"] for item in result["decisions"]))

    def test_other_analysts_decisions_are_left_out_and_marked_when_replaced(self):
        self.record(11, "escalate")
        self.record(12, "escalate")
        self.analyst = "Sam"
        self.record(12, "dismiss")  # another analyst replaces the decision on alert 12
        self.record(13, "dismiss")
        self.analyst = "Alex"

        result = self.list_mine()

        self.assertEqual([item["row_id"] for item in result["decisions"]], [12, 11])
        current = {item["row_id"]: item["is_current"] for item in result["decisions"]}
        self.assertEqual(current, {12: False, 11: True})
        replaced = {item["row_id"]: item["replaced_by"] for item in result["decisions"]}
        self.assertIsNone(replaced[11])
        self.assertEqual(
            {key: replaced[12][key] for key in ("analyst", "decision")},
            {"analyst": "Sam", "decision": "dismiss"},
        )
        self.assertTrue(replaced[12]["recorded_at"])

    def test_limit_shortens_the_list_but_not_the_total(self):
        for row_id in (11, 12, 13):
            self.record(row_id, "dismiss")

        result = self.list_mine(limit=2)

        self.assertEqual(result["total_alerts"], 3)
        self.assertEqual(result["shown"], 2)
        self.assertEqual([item["row_id"] for item in result["decisions"]], [13, 12])

    def test_invalid_limit_and_no_analyst_return_errors(self):
        for limit in (0, 51, True, "5"):
            with self.subTest(limit=limit):
                self.assertIn("error", self.list_mine(limit=limit))
        self.analyst = None
        self.assertIn("No analyst is signed in", self.list_mine()["error"])

if __name__ == "__main__":
    unittest.main()
