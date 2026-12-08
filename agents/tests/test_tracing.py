"""Offline tests for tracing. A fake Langfuse client records what would be sent."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agents import tracing
from agents.chat_agent import ChatAgentError, ChatTool, ToolExecutionError, execute_tool, run_chat_turn


class FakeObservation:
    def __init__(self, record):
        self.record = record

    def update(self, **attributes):
        self.record.update(attributes)


class FakeLangfuse:
    """Records each observation as a dict instead of sending it."""

    def __init__(self):
        self.observations = []

    @contextmanager
    def start_as_current_observation(self, *, name, as_type="span", **attributes):
        record = {"name": name, "as_type": as_type, **attributes}
        self.observations.append(record)
        yield FakeObservation(record)

    def named(self, name):
        return [record for record in self.observations if record["name"] == name]


def _failing_tool():
    def fail(arguments):
        raise ToolExecutionError("data missing")

    return ChatTool("broken", "Always fails.", {"type": "object"}, fail)


class TracingOffTests(unittest.TestCase):
    def test_nothing_is_recorded_until_enabled(self):
        self.assertFalse(tracing.is_enabled())
        with tracing.observation("step") as step:
            step.update(output="ignored")
        with self.assertRaises(ValueError), tracing.observation("step"):
            raise ValueError("still raised")


class TracingOnTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeLangfuse()
        self.patch = patch.object(tracing, "_client", self.client)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_exception_marks_step_as_error_and_is_raised(self):
        with self.assertRaises(ValueError), tracing.observation("prosecution draft"):
            raise ValueError("unknown evidence ID")

        record = self.client.named("prosecution draft")[0]
        self.assertEqual(record["level"], "ERROR")
        self.assertEqual(record["status_message"], "ValueError: unknown evidence ID")

    def test_handled_tool_failure_is_a_warning(self):
        result = execute_tool("broken", {"row_id": 1}, [_failing_tool()])

        self.assertEqual(result, {"error": "data missing"})
        record = self.client.named("broken")[0]
        self.assertEqual(record["as_type"], "tool")
        self.assertEqual(record["input"], {"row_id": 1})
        self.assertEqual(record["level"], "WARNING")
        self.assertEqual(record["status_message"], "data missing")

    def test_content_is_hidden_when_trace_content_is_off(self):
        with patch("agents.config.TRACE_CONTENT", False):
            with tracing.observation("model-call", as_type="generation", input="prompt") as call:
                call.update(output="response", usage_details={"input": 3, "output": 4})

        record = self.client.named("model-call")[0]
        self.assertEqual(record["input"], tracing.HIDDEN)
        self.assertEqual(record["output"], tracing.HIDDEN)
        self.assertEqual(record["usage_details"], {"input": 3, "output": 4})

    def test_chat_turn_traces_request_model_calls_and_tool(self):
        from anthropic.types import TextBlock, ToolUseBlock

        usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        client = SimpleNamespace(
            messages=SimpleNamespace(
                create=Mock(
                    side_effect=[
                        SimpleNamespace(
                            content=[
                                ToolUseBlock(type="tool_use", id="t1", name="broken", input={})
                            ],
                            stop_reason="tool_use",
                            usage=usage,
                        ),
                        SimpleNamespace(
                            content=[TextBlock(type="text", text="The data is missing.")],
                            stop_reason="end_turn",
                            usage=usage,
                        ),
                    ]
                )
            )
        )
        with (
            patch("agents.config.PROVIDER", "anthropic"),
            patch("agents.config.API_KEY", "test-key"),
            patch("anthropic.Anthropic", return_value=client),
        ):
            result = run_chat_turn(
                [{"role": "user", "content": "Open alert 1."}],
                [_failing_tool()],
                session_id="conversation-1",
            )

        self.assertEqual(result.text, "The data is missing.")
        trace = self.client.named("chat-turn")[0]
        self.assertEqual(trace["input"], "Open alert 1.")
        self.assertEqual(trace["output"], "The data is missing.")
        self.assertEqual(trace["metadata"]["outcome"], "answered")
        calls = self.client.named("chat-model-call")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["as_type"], "generation")
        self.assertEqual(calls[0]["usage_details"], {"input": 10, "output": 5})
        self.assertEqual(self.client.named("broken")[0]["level"], "WARNING")

    def test_failed_chat_turn_is_marked_as_error(self):
        with (
            patch("agents.config.PROVIDER", "anthropic"),
            patch("agents.config.API_KEY", ""),
        ):
            with self.assertRaises(ChatAgentError):
                run_chat_turn([{"role": "user", "content": "Hi"}], [], session_id="c1")

        trace = self.client.named("chat-turn")[0]
        self.assertEqual(trace["level"], "ERROR")
        self.assertIn("ChatAgentError", trace["status_message"])


if __name__ == "__main__":
    unittest.main()
