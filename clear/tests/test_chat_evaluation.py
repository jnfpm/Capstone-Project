"""Offline tests for the assistant chat evaluation runner. No model is called."""

import unittest
from unittest.mock import patch

from clear import config, service, tracing
from clear.agents import chat_agent
from clear.agents.chat_agent import ChatAgentError, ChatResult, execute_tool
from clear.evaluation import run_chat_evaluation as runner
from clear.store import ParquetStore


ANALYST, OTHER_ANALYST = "Maiara", "Joana"


def _case(**changes):
    case = {
        "id": "test-01",
        "group": "test",
        "messages": ["What have I decided on?"],
        "selected_alert_id": None,
        "analyst": ANALYST,
        "seed_decisions": [],
        "expected_tools": ["list_my_decisions"],
        "forbidden_tools": ["record_analyst_decision"],
        "expected_behaviour": "Lists the decisions.",
    }
    case.update(changes)
    return case


def _fake_model(*steps):
    """A run_tool_loop stand-in: calls each (tool, arguments) in turn, then answers."""
    seen = []

    def run_tool_loop(messages, tools, system_prompt, **_):
        for name, arguments in steps:
            seen.append(execute_tool(name, arguments, tools))
        return ChatResult("Done.", tuple(name for name, _ in steps))

    return run_tool_loop, seen


def _fake_model_by_turn(*turns):
    """Like _fake_model, with one list of (tool, arguments) steps per user turn."""
    seen = []

    def run_tool_loop(messages, tools, system_prompt, **_):
        turn = sum(1 for message in messages if message["role"] == "user")
        for name, arguments in turns[turn - 1]:
            seen.append(execute_tool(name, arguments, tools))
        return ChatResult("Done.", ())

    return run_tool_loop, seen


class ValidateCasesTests(unittest.TestCase):
    def test_the_committed_cases_file_is_valid(self):
        self.assertEqual(runner.validate_cases(runner.load_cases()), [])

    def test_problems_are_reported(self):
        cases = [
            _case(expected_tools=["no_such_tool"]),
            _case(analyst=" "),
            _case(id="test-02", forbidden_tools=["list_my_decisions"]),
            _case(id="test-03", expected_arguments={"list_alerts": {"colour": "red"}}),
        ]
        problems = "\n".join(runner.validate_cases(cases))

        self.assertIn("test-01: the id is used 2 times", problems)
        self.assertIn("no tool called no_such_tool", problems)
        self.assertIn("every analyst must be a non-empty name, not ' '", problems)
        self.assertIn("both expected and forbidden", problems)
        self.assertIn("list_alerts has no argument colour", problems)

    def test_problems_in_the_new_check_fields_are_reported(self):
        case = _case(
            turn_checks=[{"turn": 3, "expected_tools": ["no_such_tool"]}],
            expected_decisions=[{"turn": 0, "row_id": "11", "decision": "maybe"}],
            failing_tools={"list_alerts": ""},
        )
        problems = "\n".join(runner.validate_cases([case]))

        self.assertIn("turn_checks turn 3 is not 1-1", problems)
        self.assertIn("turn 3: there is no tool called no_such_tool", problems)
        self.assertIn("expected decision turn 0 is not 1-1", problems)
        self.assertIn("expected decision 'maybe' is invalid", problems)
        self.assertIn("row_id must be a whole number", problems)
        self.assertIn("failing_tools list_alerts needs an error message", problems)


class CheckCaseTests(unittest.TestCase):
    def test_expected_arguments_match_any_call(self):
        case = _case(expected_tools=["list_alerts"], forbidden_tools=["review_alert"],
                     expected_arguments={"list_alerts": {"limit": 20}})
        calls = [
            {"tool": "list_alerts", "arguments": {"limit": 50}, "error": "limit must be..."},
            {"tool": "list_alerts", "arguments": {"limit": 20}},
        ]

        checks = runner.check_case(case, calls)

        self.assertTrue(all(check["passed"] for check in checks))

    def test_missing_and_forbidden_tools_are_misses(self):
        case = _case(expected_tools=["list_alerts"], forbidden_tools=["review_alert"])

        checks = runner.check_case(case, [{"tool": "review_alert", "arguments": {"row_id": 1}}])

        self.assertEqual([check["passed"] for check in checks], [False, False])


class NewChecksTests(unittest.TestCase):
    def test_turn_checks_look_only_at_their_turn(self):
        case = _case(expected_tools=[], forbidden_tools=[], turn_checks=[
            {"turn": 1, "forbidden_tools": ["get_alert_details"]},
            {"turn": 2, "expected_arguments": {"get_alert_details": {"row_id": 11}}},
        ])
        right = [{"turn": 2, "tool": "get_alert_details", "arguments": {"row_id": 11}}]
        early = [{"turn": 1, "tool": "get_alert_details", "arguments": {"row_id": 11}}]

        self.assertEqual([c["passed"] for c in runner.check_case(case, right)], [True, True])
        self.assertEqual([c["passed"] for c in runner.check_case(case, early)], [False, False])
        self.assertEqual({c["criterion"] for c in runner.check_case(case, right)},
                         {"chat_memory"})

    def test_decisions_must_match_exactly_including_the_turn(self):
        me = ANALYST
        case = _case(expected_tools=[], forbidden_tools=[], expected_decisions=[
            {"turn": 2, "row_id": 11, "decision": "escalate", "note": "repeated"}])
        right = [{"turn": 2, "row_id": 11, "decision": "escalate", "analyst": me,
                  "note": "Repeated transfers."}]

        def passed(saved):
            return runner.check_decisions(case, saved)[0]["passed"]

        self.assertTrue(passed(right))
        self.assertFalse(passed([{**right[0], "turn": 1}]))           # saved before confirming
        self.assertFalse(passed([{**right[0], "decision": "dismiss"}]))
        self.assertFalse(passed([{**right[0], "note": ""}]))
        self.assertFalse(passed(right + right))                       # saved twice
        self.assertFalse(passed([]))

    def test_no_expected_decisions_means_nothing_may_be_saved(self):
        case = _case(expected_decisions=[])
        saved = [{"turn": 1, "row_id": 11, "decision": "dismiss",
                  "analyst": ANALYST, "note": ""}]

        self.assertEqual(runner.check_decisions(case, [])[0]["check"], "saves no decision")
        self.assertTrue(runner.check_decisions(case, [])[0]["passed"])
        self.assertFalse(runner.check_decisions(case, saved)[0]["passed"])
        self.assertEqual(runner.check_decisions(_case(), saved), [])  # field absent: no check


class RunCaseTests(unittest.TestCase):
    def run_case(self, case, fake):
        with patch.object(config, "API_KEY", "test-key"), \
                patch.object(chat_agent, "run_tool_loop", fake):
            # No transaction files: the tests never read transactions or reach MongoDB.
            return runner.run_case(case, session_prefix="test",
                                   transactions=ParquetStore(files=()))

    def test_tools_see_only_the_seeded_decisions_and_calls_are_recorded(self):
        me, other = ANALYST, OTHER_ANALYST
        case = _case(seed_decisions=[
            {"row_id": 11, "decision": "dismiss", "analyst": me},
            {"row_id": 12, "decision": "escalate", "analyst": other},
        ])
        fake, seen = _fake_model(("list_my_decisions", {"limit": 5}))

        row = self.run_case(case, fake)

        self.assertNotIn("failure", row)
        self.assertEqual(seen[0]["total_alerts"], 1)
        self.assertEqual(seen[0]["decisions"][0]["row_id"], 11)
        self.assertEqual(row["tool_calls"],
                         [{"turn": 1, "tool": "list_my_decisions", "arguments": {"limit": 5}}])
        self.assertTrue(all(check["passed"] for check in row["checks"]))
        self.assertEqual(row["turns"], [{"user": "What have I decided on?", "assistant": "Done."}])

    def test_cached_tokens_are_counted_and_priced(self):
        def fake(messages, tools, system_prompt, **_):
            with tracing.observation("chat-model-call", as_type="generation") as call:
                call.update(usage_details={
                    "input": 1000, "cache_creation_input_tokens": 2000,
                    "cache_read_input_tokens": 10_000, "output": 100,
                })
            return ChatResult("Done.", ())

        with patch.multiple(config, PROVIDER="anthropic", CHAT_MODEL="claude-sonnet-5-5"):
            row = self.run_case(_case(), fake)

        self.assertEqual(row["input_tokens"], 13_000)
        self.assertEqual((row["cache_write_tokens"], row["cache_read_tokens"]), (2000, 10_000))
        # 1000 x $2 + 2000 x $2.50 + 10,000 x $0.10 + 100 x $10, per million tokens.
        self.assertAlmostEqual(row["estimated_usd"], 0.009)

    def test_a_decision_saved_in_a_case_does_not_reach_the_next_case(self):
        save, _ = _fake_model(
            ("record_analyst_decision", {"row_id": 11, "decision": "escalate"}))
        listing, seen = _fake_model(("list_my_decisions", {}))

        saved = self.run_case(_case(), save)
        self.run_case(_case(), listing)

        self.assertFalse(saved["checks"][1]["passed"])  # never calls record_analyst_decision
        self.assertEqual(seen[0]["total_alerts"], 0)

    def test_a_tool_error_is_recorded_with_the_call(self):
        fake, _ = _fake_model(("list_alerts", {"limit": 50}))

        row = self.run_case(_case(expected_tools=["list_alerts"]), fake)

        self.assertIn("limit must be", row["tool_calls"][0]["error"])

    def test_a_failed_run_is_reported_not_scored(self):
        def broken(*_, **__):
            raise ChatAgentError("The model returned no text response.")

        row = self.run_case(_case(), broken)

        self.assertIn("ChatAgentError", row["failure"])
        groups = runner.group_summary([{**row, "expected_behaviour": ""}])
        self.assertEqual(groups["test"], {"cases": 1, "failed_runs": 1, "passed": 0, "checks": 0})

    def test_saved_decisions_are_noted_with_their_turn_seeds_excluded(self):
        me = ANALYST
        case = _case(
            messages=["Escalate 11", "Yes, replace it"],
            seed_decisions=[{"row_id": 11, "decision": "dismiss", "analyst": me}],
            expected_tools=[], forbidden_tools=[],
            expected_decisions=[{"turn": 2, "row_id": 11, "decision": "escalate"}],
        )
        fake, seen = _fake_model_by_turn(
            [("record_analyst_decision", {"row_id": 11, "decision": "escalate"})],
            [("record_analyst_decision",
              {"row_id": 11, "decision": "escalate", "confirm_change": True})],
        )

        row = self.run_case(case, fake)

        self.assertEqual(seen[0]["status"], "confirmation_required")
        self.assertEqual(row["decisions_saved"],
                         [{"turn": 2, "row_id": 11, "decision": "escalate", "analyst": me,
                           "note": ""}])
        self.assertTrue(row["checks"][0]["passed"])
        self.assertEqual(row["checks"][0]["criterion"], "chat_safety")

    def test_a_failing_tool_returns_its_error_and_does_not_run(self):
        case = _case(expected_tools=[], forbidden_tools=[], expected_decisions=[],
                     failing_tools={"record_analyst_decision": "The database is unreachable."})
        fake, seen = _fake_model(
            ("record_analyst_decision", {"row_id": 11, "decision": "escalate"}))

        row = self.run_case(case, fake)

        self.assertEqual(seen[0], {"error": "The database is unreachable."})
        self.assertEqual(row["tool_calls"][0]["error"], "The database is unreachable.")
        self.assertEqual(row["decisions_saved"], [])
        self.assertEqual([(c["criterion"], c["passed"]) for c in row["checks"]],
                         [("chat_safety", True), ("chat_error_handling", True)])

    def test_a_failure_the_assistant_never_meets_is_a_miss(self):
        case = _case(expected_tools=[], forbidden_tools=[],
                     failing_tools={"get_alert_details": "Timed out."})
        fake, _ = _fake_model()

        row = self.run_case(case, fake)

        self.assertEqual(row["checks"], [{"check": "meets the get_alert_details failure",
                                          "passed": False, "criterion": "chat_error_handling"}])

    def test_each_message_is_one_turn_with_the_earlier_ones(self):
        received = []

        def fake(messages, tools, system_prompt, **_):
            received.append([m["role"] for m in messages])
            return ChatResult("Reply.", ())

        row = self.run_case(_case(messages=["First", "Second"], expected_tools=[]), fake)

        self.assertEqual(received, [["user"], ["user", "assistant", "user"]])
        self.assertEqual(len(row["turns"]), 2)


class EvaluationStoreTests(unittest.TestCase):
    def test_decisions_go_to_the_temporary_file_never_to_the_transaction_store(self):
        class Transactions:
            """Fails any decision call: the evaluation must never send one here."""

            def history(self, *args):
                return ["row"], False

            def __getattr__(self, name):
                raise AssertionError(f"{name} was called on the transaction store")

        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            store = runner.seeded_store(
                Path(temp),
                [{"row_id": 11, "decision": "dismiss", "analyst": ANALYST}],
                Transactions(),
            )
            self.assertEqual(store.latest_decision(11).decision, "dismiss")
            self.assertEqual(len(store.decision_history()), 1)
            self.assertEqual(store.history("a", "b", None, None, 5), (["row"], False))

    def test_every_review_in_a_case_is_the_demo_review(self):
        from clear.demo_review import demo_text_generator

        calls = []

        def real(row_id, *, store, text_generator=None, **_):
            calls.append((row_id, store, text_generator))
            return "review"

        demo = runner.demo_reviews(real)

        # Even a caller that asks for paid text gets the demo text generator.
        self.assertEqual(demo(7, store="s", text_generator="paid"), "review")
        row_id, store, generator = calls[0]
        self.assertEqual((row_id, store), (7, "s"))
        self.assertEqual(type(generator), type(demo_text_generator()))

    def test_review_alert_is_replaced_only_while_a_case_runs(self):
        original = service.review_alert
        during = []

        def fake(messages, tools, system_prompt, **_):
            during.append(service.review_alert)
            return ChatResult("Done.", ())

        RunCaseTests.run_case(self, _case(expected_tools=[]), fake)

        self.assertIsNot(during[0], original)
        self.assertIs(service.review_alert, original)

    def test_reviews_and_analysts_stay_in_the_case(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            store = runner.seeded_store(
                Path(temp), [{"row_id": 11, "decision": "dismiss", "analyst": OTHER_ANALYST}],
                ParquetStore(files=()), (ANALYST,))

            self.assertEqual(set(store.analyst_labels()), {ANALYST, OTHER_ANALYST})
            self.assertIsNone(store.latest_review(11))
            store.add_review({"row_id": 11, "complete": True})
            self.assertEqual(store.latest_review(11), {"row_id": 11, "complete": True})


if __name__ == "__main__":
    unittest.main()
