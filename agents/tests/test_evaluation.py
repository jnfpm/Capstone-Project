"""Verify the evaluation log without sending any model requests."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import ANY, patch

from agents import service, tracing
from agents.evaluation import run_evaluation as runner
from agents.contracts import AgentReport, Finding
from agents.evaluation.run_evaluation import evaluate, main
from agents.reference_cases import CASE_NAMES, build_reference_context


class EvaluationTests(unittest.TestCase):
    @patch.multiple("agents.config", PROVIDER="anthropic", MODEL="claude-opus-5-5")
    def test_cache_counts_and_savings_include_uncached_report(self):
        response = SimpleNamespace(usage=SimpleNamespace(
            input_tokens=100, output_tokens=10,
            cache_creation_input_tokens=1000, cache_read_input_tokens=2000,
        ))
        with runner.collect_steps(steps := []):
            with tracing.observation("chat-model-call", as_type="generation") as call:
                call.update(usage_details=tracing.anthropic_usage(response),
                            metadata={"cache_requested": True})
            with tracing.observation("model-call", as_type="generation") as call:
                call.update(usage_details={"input": 900, "output": 90})
        usage = runner.usage_summary(steps)
        self.assertEqual(usage["input"], 4000)
        self.assertEqual(usage["output"], 100)
        self.assertAlmostEqual(usage["without_cache_usd"], 0.018)
        self.assertAlmostEqual(usage["estimated_usd"], 0.0114)
        self.assertAlmostEqual(usage["savings_usd"], 0.0066)

    @patch.multiple("agents.config", PROVIDER="anthropic", MODEL="claude-opus-5-5")
    def test_cache_write_without_reuse_costs_more(self):
        call = dict(input=0, output=10, cache_requested=True,
                    cache_creation_input_tokens=1000, cache_read_input_tokens=0)
        self.assertAlmostEqual(runner.usage_summary([call])["savings_usd"], -0.001)
        del call["cache_read_input_tokens"]
        self.assertIsNone(runner.usage_summary([call])["input"])
        self.assertNotIn("estimated_usd", runner.usage_summary([call]))

    @patch.multiple("agents.config", PROVIDER="google", MODEL="gemini")
    def test_other_models_do_not_use_opus_prices(self):
        usage = runner.usage_summary([{"input": 100, "output": 20}])
        self.assertEqual(usage["input"], 100)
        self.assertNotIn("estimated_usd", usage)

    def test_ibm_preview_never_calls_agents_or_langfuse(self):
        with (
            patch("sys.argv", ["run_evaluation.py", "--ibm-validation", "3391195"]),
            patch.object(runner, "check_empty_case", return_value=True),
            patch.object(runner, "prepare_ibm") as prepare,
            patch.object(runner, "evaluate_case") as evaluate_case,
            patch.object(tracing, "enable") as enable,
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            prepare.assert_called_once_with(3391195, "val")
            evaluate_case.assert_not_called()
            enable.assert_not_called()

    def test_test_alert_cannot_enter_validation(self):
        with (
            patch("sys.argv", ["run_evaluation.py", "--live", "--ibm-validation", "4208632"]),
            patch("sys.stderr"),
            patch.object(service, "build_alert_case") as build,
            self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 2)
        build.assert_not_called()

    def test_changed_split_stops_before_scoring(self):
        with (
            patch.object(service, "_find_alert", return_value=("test", None)),
            patch.object(service, "build_alert_case") as build,
            self.assertRaisesRegex(ValueError, "expected val"),
        ):
            runner.prepare_ibm(3391195, "val")
        build.assert_not_called()

    def test_live_ibm_passes_only_context_to_both_agents(self):
        context = replace(build_reference_context(CASE_NAMES[0]), older_history=lambda: ())
        with (
            TemporaryDirectory() as tmp,
            patch.object(runner, "RESULTS", Path(tmp)),
            patch("sys.argv", ["run_evaluation.py", "--live", "--ibm-validation", "3391195"]),
            patch("agents.config.API_KEY", "fake"),
            patch.object(runner, "check_empty_case", return_value=True),
            patch.object(service, "_find_alert", return_value=("val", None)),
            patch.object(service, "build_alert_case") as build,
            patch.object(runner, "evaluate") as review,
            patch.object(tracing, "enable", return_value=True),
            patch.object(tracing, "request_trace") as request,
            patch.object(tracing, "flush"),
            patch("builtins.print"),
        ):
            build.return_value.context = context
            review.side_effect = [
                dict(agent=role, steps=[], calls=1, repeats=0, input=10, output=5,
                     seconds=1, report={"findings": []})
                for role in ("prosecution", "defense")
            ]
            self.assertEqual(main(), 0)
            build.assert_called_once_with(3391195, store=ANY)
            self.assertEqual(request.call_args.args[0], "evaluation-ibm-val-3391195")
            self.assertEqual([call.args for call in review.call_args_list],
                             [(context, "prosecution"), (context, "defense")])

    def test_offline_case_never_enables_tracing(self):
        with (
            patch("sys.argv", ["run_evaluation.py"]),
            patch("agents.evaluation.run_evaluation.check_empty_case", return_value=True),
            patch.object(tracing, "enable") as enable,
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            enable.assert_not_called()

    def test_live_case_groups_reports_and_flushes_even_on_failure(self):
        for failed in (False, True):
            with (
                self.subTest(failed=failed),
                TemporaryDirectory() as tmp,
                patch("agents.evaluation.run_evaluation.RESULTS", Path(tmp)),
                patch("sys.argv", ["run_evaluation.py", "--live", "--cases", "01"]),
                patch("agents.config.API_KEY", "fake"),
                patch("agents.evaluation.run_evaluation.check_empty_case", return_value=True),
                patch("agents.evaluation.run_evaluation.evaluate") as review,
                patch.object(tracing, "enable", return_value=True) as enable,
                patch.object(tracing, "request_trace") as request,
                patch.object(tracing, "flush") as flush,
                patch("builtins.print"),
            ):
                row = dict(steps=[], calls=1, repeats=0, input=10, output=5, seconds=1)
                result = {"failure": "ValueError"} if failed else {"report": {"findings": []}}
                review.side_effect = [dict(row, agent=role, **result)
                                      for role in ("prosecution", "defense")]
                self.assertEqual(main(), int(failed))
                enable.assert_called_once()
                request.assert_called_once()
                self.assertEqual(request.call_args.args[0], "evaluation-" + CASE_NAMES[0])
                trace = request.return_value.__enter__.return_value
                update = trace.update.call_args.kwargs
                if failed:
                    self.assertEqual(update["level"], "ERROR")
                    review.assert_called_once()
                else:
                    self.assertEqual(set(update["output"]["reports"]), {"prosecution", "defense"})
                flush.assert_called_once()

    def test_connection_check_does_not_run_cases(self):
        with (
            patch("sys.argv", ["run_evaluation.py", "--check-langfuse"]),
            patch.object(tracing, "enable", return_value=True),
            patch.object(tracing, "request_trace") as request,
            patch.object(tracing, "flush") as flush,
            patch("agents.evaluation.run_evaluation.check_empty_case") as offline,
            patch("agents.evaluation.run_evaluation.evaluate") as live,
            patch("builtins.print"),
        ):
            self.assertEqual(main(), 0)
            request.assert_called_once()
            flush.assert_called_once()
            offline.assert_not_called()
            live.assert_not_called()

    def test_records_tool_failures_repeated_requests_and_token_totals(self):
        context = build_reference_context(CASE_NAMES[0])

        def fake_report(context, investigation):
            for count in (12, 15):
                with tracing.observation("model-call", as_type="generation") as call:
                    call.update(usage_details={"input": count, "output": 3})
                with tracing.observation("history", as_type="tool", input={}) as tool:
                    tool.update(output={"error": "History unavailable"})
            return AgentReport("prosecution", [Finding("Check", [investigation.seen[0].id])])

        with patch("agents.prosecution.create_report", side_effect=fake_report):
            row = evaluate(context, "prosecution")
        self.assertIn("report", row)
        self.assertEqual((row["calls"], row["input"], row["output"]), (2, 27, 6))
        self.assertEqual(row["repeats"], 1)
        self.assertEqual(row["steps"][1]["error"], "History unavailable")

    def test_failed_call_has_unknown_usage_and_no_report(self):
        def fail(context, investigation):
            with tracing.observation("model-call", as_type="generation"):
                raise RuntimeError("private error details")

        with patch("agents.defense.create_report", side_effect=fail):
            row = evaluate(build_reference_context(CASE_NAMES[0]), "defense")
        self.assertEqual(row["failure"], "RuntimeError")
        self.assertIsNone(row["input"])
        self.assertIsNone(row["output"])
        self.assertNotIn("report", row)
        self.assertNotIn("private error details", str(row))
