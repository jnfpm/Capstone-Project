"""Run a multi-turn chat with a small, allowlisted set of application tools."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from agents import config, tracing

MAX_TOOL_CALLS_PER_TURN = 1

CHAT_SYSTEM_PROMPT = """You are CLEAR, an assistant for AML alert analysts.
Answer using the conversation and tool results. Do not invent case facts or legal
rules. Explain that model scores and agent findings are not proof of wrongdoing.
Use tools when needed. Ask the user for an alert row_id if one is not available.
Never claim a tool succeeded unless its result confirms success. If a tool result
contains an error, explain it clearly and suggest a safe next step.
To describe what an alert contains, use get_alert_details; run review_alert only
when the analyst wants the prosecution/defense review. The analyst makes every
decision: record a decision only when the analyst explicitly states one, and
never replace an existing decision without the analyst's confirmation."""


@dataclass(frozen=True)
class ChatTool:
    name: str
    description: str
    parameters: dict[str, object]
    execute: Callable[[dict[str, object]], dict[str, object]]


@dataclass(frozen=True)
class ChatResult:
    text: str
    tools_used: tuple[str, ...]


class ChatAgentError(RuntimeError):
    """Raised when the configured chat provider cannot complete a turn."""


class ToolExecutionError(RuntimeError):
    """Raised when an application tool cannot complete its requested action."""


def execute_tool(
    name: str,
    arguments: object,
    tools: Sequence[ChatTool],
) -> dict[str, object]:
    """Execute one registered tool and return tool failures as readable results.

    Each call is traced as a tool span. A returned error is a failure the code
    handles, so it is marked WARNING rather than ERROR.
    """
    with tracing.observation(name, as_type="tool", input=arguments) as span:
        result = _execute_tool(name, arguments, tools)
        if "error" in result:
            span.update(output=result, level="WARNING", status_message=str(result["error"]))
        else:
            span.update(output=result)
        return result


def _execute_tool(
    name: str,
    arguments: object,
    tools: Sequence[ChatTool],
) -> dict[str, object]:
    tool = next((candidate for candidate in tools if candidate.name == name), None)
    if tool is None:
        return {"error": f"Unknown tool: {name}."}
    if not isinstance(arguments, dict):
        return {"error": f"Arguments for {name} must be an object."}

    try:
        return tool.execute(arguments)
    except ToolExecutionError as error:
        return {"error": str(error)}


def run_chat_turn(
    messages: Sequence[Mapping[str, str]],
    tools: Sequence[ChatTool],
    *,
    selected_alert_id: int | None = None,
    session_id: str | None = None,
) -> ChatResult:
    """Answer one user turn, allowing at most one tool call.

    Each call is one trace, linked to its conversation through session_id.
    """
    last = messages[-1] if messages else None
    question = last.get("content") if isinstance(last, Mapping) else None
    with tracing.request_trace("chat-turn", session_id=session_id, input=question) as trace:
        trace.update(metadata={"selected_alert_id": selected_alert_id})
        result = _run_chat_turn(messages, tools, selected_alert_id=selected_alert_id)
        trace.update(
            output=result.text,
            metadata={"outcome": "answered", "tools_used": list(result.tools_used)},
        )
        return result


def _run_chat_turn(
    messages: Sequence[Mapping[str, str]],
    tools: Sequence[ChatTool],
    *,
    selected_alert_id: int | None,
) -> ChatResult:
    if not config.API_KEY:
        raise ChatAgentError(f"{config.KEY_NAME} is empty. Add it to the project .env file.")
    if not messages:
        raise ValueError("At least one conversation message is required.")
    for message in messages:
        if message.get("role") not in {"user", "assistant"} or not isinstance(
            message.get("content"), str
        ):
            raise ValueError("Conversation messages must have a user/assistant role and text.")

    system_prompt = CHAT_SYSTEM_PROMPT
    if selected_alert_id is not None:
        system_prompt += (
            f"\nThe analyst selected alert row_id={selected_alert_id}. "
            "Use this ID when a review tool call is appropriate."
        )

    if config.PROVIDER == "google":
        return _run_google_turn(messages, tools, system_prompt)
    if config.PROVIDER == "anthropic":
        return _run_anthropic_turn(messages, tools, system_prompt)
    raise ChatAgentError(f"Unsupported provider: {config.PROVIDER!r}.")


def _run_google_turn(
    messages: Sequence[Mapping[str, str]],
    tools: Sequence[ChatTool],
    system_prompt: str,
) -> ChatResult:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.API_KEY)
    contents = [
        types.Content(
            role="model" if message["role"] == "assistant" else "user",
            parts=[types.Part(text=message["content"])],
        )
        for message in messages
    ]
    function_declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters=types.Schema.model_validate(tool.parameters),
        )
        for tool in tools
    ]
    tool_config = (
        [types.Tool(function_declarations=function_declarations)] if function_declarations else None
    )
    tools_used: list[str] = []

    for tool_call_count in range(MAX_TOOL_CALLS_PER_TURN + 1):
        with tracing.observation(
            "chat-model-call",
            as_type="generation",
            model=config.MODEL,
            input=tracing.to_jsonable(contents),
        ) as generation:
            try:
                request_config = types.GenerateContentConfig.model_validate(
                    {
                        "system_instruction": system_prompt,
                        "tools": tool_config
                        if tool_call_count < MAX_TOOL_CALLS_PER_TURN
                        else None,
                    }
                )
                response = client.models.generate_content(
                    model=config.MODEL,
                    contents=contents,
                    config=request_config,
                )
            except genai.errors.APIError as error:
                raise ChatAgentError(f"The Google model request failed: {error}") from error
            candidate = response.candidates[0] if response.candidates else None
            generation.update(
                output=tracing.to_jsonable(getattr(candidate, "content", None)),
                usage_details=tracing.google_usage(response),
                metadata={"finish_reason": str(getattr(candidate, "finish_reason", None))},
            )

        candidate = response.candidates[0] if response.candidates else None
        content = candidate.content if candidate is not None else None
        parts = content.parts if content is not None and content.parts else []
        function_calls = [part.function_call for part in parts if part.function_call]
        if not function_calls:
            answer = response.text
            if not answer:
                raise ChatAgentError("The Google model returned no text response.")
            return ChatResult(answer, tuple(tools_used))
        if tool_call_count == MAX_TOOL_CALLS_PER_TURN:
            raise ChatAgentError("The model requested another tool after the per-turn limit.")
        if content is None:
            raise ChatAgentError("The Google model returned a tool call without message content.")

        contents.append(content)
        if len(function_calls) > 1:
            for function_call in function_calls:
                if not function_call.name:
                    raise ChatAgentError("The Google model returned a tool call without a name.")
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=function_call.name,
                                response={"error": "Only one tool can run per chat turn."},
                            )
                        ],
                    )
                )
            continue

        function_call = function_calls[0]
        if not function_call.name:
            raise ChatAgentError("The Google model returned a tool call without a name.")
        result = execute_tool(function_call.name, function_call.args, tools)
        tools_used.append(function_call.name)
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_function_response(
                        name=function_call.name,
                        response=result,
                    )
                ],
            )
        )

    raise ChatAgentError("The model did not complete the chat turn.")


def _run_anthropic_turn(
    messages: Sequence[Mapping[str, str]],
    tools: Sequence[ChatTool],
    system_prompt: str,
) -> ChatResult:
    import anthropic
    from anthropic.types import (
        AssistantMessageParam,
        MessageParam,
        TextBlock,
        TextBlockParam,
        ToolParam,
        ToolResultBlockParam,
        ToolUseBlock,
        ToolUseBlockParam,
        UserMessageParam,
    )

    client = anthropic.Anthropic(api_key=config.API_KEY)
    conversation: list[MessageParam] = []
    for message in messages:
        if message["role"] == "assistant":
            conversation.append(
                AssistantMessageParam(role="assistant", content=message["content"])
            )
        else:
            conversation.append(UserMessageParam(role="user", content=message["content"]))
    tool_specs: list[ToolParam] = [
        ToolParam(name=tool.name, description=tool.description, input_schema=tool.parameters)
        for tool in tools
    ]
    tools_used: list[str] = []

    for tool_call_count in range(MAX_TOOL_CALLS_PER_TURN + 1):
        with tracing.observation(
            "chat-model-call",
            as_type="generation",
            model=config.MODEL,
            input=tracing.to_jsonable(conversation),
        ) as generation:
            try:
                response = client.messages.create(
                    model=config.MODEL,
                    max_tokens=config.ANTHROPIC_MAX_TOKENS,
                    system=system_prompt,
                    messages=conversation,
                    tools=tool_specs if tool_call_count < MAX_TOOL_CALLS_PER_TURN else [],
                )
            except anthropic.APIError as error:
                raise ChatAgentError(f"The Anthropic model request failed: {error}") from error
            generation.update(
                output=tracing.to_jsonable(response.content),
                usage_details=tracing.anthropic_usage(response),
                metadata={"stop_reason": response.stop_reason},
            )
            if response.stop_reason == "max_tokens":
                raise ChatAgentError(
                    "The model response reached its token limit and was incomplete."
                )

        tool_uses = [block for block in response.content if isinstance(block, ToolUseBlock)]
        if not tool_uses:
            answer = "".join(
                block.text for block in response.content if isinstance(block, TextBlock)
            )
            if not answer:
                raise ChatAgentError("The Anthropic model returned no text response.")
            return ChatResult(answer, tuple(tools_used))
        if tool_call_count == MAX_TOOL_CALLS_PER_TURN:
            raise ChatAgentError("The model requested another tool after the per-turn limit.")

        assistant_content: list[TextBlockParam | ToolUseBlockParam] = []
        for block in response.content:
            if isinstance(block, TextBlock):
                assistant_content.append(TextBlockParam(type="text", text=block.text))
            elif isinstance(block, ToolUseBlock):
                assistant_content.append(
                    ToolUseBlockParam(
                        type="tool_use",
                        id=block.id,
                        name=block.name,
                        input=block.input,
                    )
                )
        conversation.append(
            AssistantMessageParam(role="assistant", content=assistant_content)
        )
        if len(tool_uses) > 1:
            results: list[ToolResultBlockParam] = [
                ToolResultBlockParam(
                    type="tool_result",
                    tool_use_id=tool_use.id,
                    content=json.dumps({"error": "Only one tool can run per chat turn."}),
                )
                for tool_use in tool_uses
            ]
        else:
            tool_use = tool_uses[0]
            result = execute_tool(tool_use.name, tool_use.input, tools)
            tools_used.append(tool_use.name)
            results = [
                ToolResultBlockParam(
                    type="tool_result",
                    tool_use_id=tool_use.id,
                    content=json.dumps(result, ensure_ascii=False),
                )
            ]
        conversation.append(UserMessageParam(role="user", content=results))

    raise ChatAgentError("The model did not complete the chat turn.")
