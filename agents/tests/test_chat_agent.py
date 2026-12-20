"""Offline tests for chat tool dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agents.chat_agent import (
    ChatTool,
    ToolExecutionError,
    _run_anthropic_turn,
    _run_google_turn,
    execute_tool,
)


def _echo_tool():
    return ChatTool(
        name="echo",
        description="Return the provided value.",
        parameters={"type": "object"},
        execute=lambda arguments: {"value": arguments["value"]},
    )


class ChatToolTests(unittest.TestCase):
    def test_registered_tool_receives_arguments(self):
        tool = ChatTool(
            name="echo",
            description="Return the provided value.",
            parameters={"type": "object"},
            execute=lambda arguments: {"value": arguments["value"]},
        )

        result = execute_tool("echo", {"value": "alert"}, [tool])

        self.assertEqual(result, {"value": "alert"})

    def test_unknown_tool_returns_error_result(self):
        self.assertEqual(execute_tool("missing", {}, []), {"error": "Unknown tool: missing."})

    def test_tool_failure_is_returned_to_the_agent(self):
        def fail(arguments):
            raise ToolExecutionError("The requested alert is unavailable.")

        tool = ChatTool(
            name="review_alert",
            description="Review one alert.",
            parameters={"type": "object"},
            execute=fail,
        )

        result = execute_tool("review_alert", {"row_id": 1}, [tool])

        self.assertEqual(result, {"error": "The requested alert is unavailable."})

    def test_non_object_arguments_return_error_result(self):
        tool = _echo_tool()

        self.assertEqual(
            execute_tool("echo", ["invalid"], [tool]),
            {"error": "Arguments for echo must be an object."},
        )

    def test_anthropic_tool_call_runs_and_returns_final_answer(self):
        from anthropic.types import TextBlock, ToolUseBlock

        client = SimpleNamespace(
            messages=SimpleNamespace(
                create=Mock(
                    side_effect=[
                        SimpleNamespace(
                            content=[
                                ToolUseBlock(
                                    type="tool_use",
                                    id="tool-1",
                                    name="echo",
                                    input={"value": "alert"},
                                )
                            ],
                            stop_reason="tool_use",
                        ),
                        SimpleNamespace(
                            content=[TextBlock(type="text", text="Alert found.")],
                            stop_reason="end_turn",
                        ),
                    ]
                )
            )
        )
        with patch("anthropic.Anthropic", return_value=client):
            result = _run_anthropic_turn(
                [{"role": "user", "content": "Check this alert."}],
                [_echo_tool()],
                "Test assistant.",
            )

        self.assertEqual(result.text, "Alert found.")
        self.assertEqual(result.tools_used, ("echo",))
        for call in client.messages.create.call_args_list:
            self.assertNotIn("cache_control", call.kwargs)
        tool_result = client.messages.create.call_args_list[1].kwargs["messages"][-1]
        self.assertEqual(tool_result["content"][0]["type"], "tool_result")

    def test_anthropic_chains_tools_across_rounds_and_in_parallel(self):
        from anthropic.types import TextBlock, ToolUseBlock

        def tool_use(tool_id):
            return ToolUseBlock(type="tool_use", id=tool_id, name="echo", input={"value": tool_id})

        client = SimpleNamespace(
            messages=SimpleNamespace(
                create=Mock(
                    side_effect=[
                        # Round 1: two tools at once. Round 2: one more tool. Then the answer.
                        SimpleNamespace(content=[tool_use("a"), tool_use("b")], stop_reason="tool_use"),
                        SimpleNamespace(content=[tool_use("c")], stop_reason="tool_use"),
                        SimpleNamespace(
                            content=[TextBlock(type="text", text="Done.")], stop_reason="end_turn"
                        ),
                    ]
                )
            )
        )
        with patch("anthropic.Anthropic", return_value=client):
            result = _run_anthropic_turn(
                [{"role": "user", "content": "Check two alerts, then a third."}],
                [_echo_tool()],
                "Test assistant.",
            )

        self.assertEqual(result.text, "Done.")
        self.assertEqual(result.tools_used, ("echo", "echo", "echo"))
        # Each round's results go back in one message: two results, then one.
        conversation = client.messages.create.call_args_list[-1].kwargs["messages"]
        tool_result_messages = [
            message
            for message in conversation
            if message["role"] == "user" and isinstance(message["content"], list)
        ]
        self.assertEqual([len(message["content"]) for message in tool_result_messages], [2, 1])

    def test_google_tool_call_runs_and_returns_final_answer(self):
        first_response = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                function_call=SimpleNamespace(
                                    name="echo", args={"value": "alert"}
                                )
                            )
                        ]
                    )
                )
            ],
            text=None,
        )
        final_response = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(function_call=None, text="Alert found.")]
                    )
                )
            ],
            text="Alert found.",
        )
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(side_effect=[first_response, final_response])
            )
        )
        with patch("google.genai.Client", return_value=client):
            result = _run_google_turn(
                [{"role": "user", "content": "Check this alert."}],
                [_echo_tool()],
                "Test assistant.",
            )

        self.assertEqual(result.text, "Alert found.")
        self.assertEqual(result.tools_used, ("echo",))


if __name__ == "__main__":
    unittest.main()
