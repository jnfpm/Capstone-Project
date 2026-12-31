"""Run a multi-turn chat with a small, allowlisted set of application tools."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from clear import config, tracing
from clear.prompts import CHAT_SYSTEM_PROMPT

MAX_TOOL_ROUNDS_PER_TURN = 5
# Arguments longer than this are cut in the action log, so a long note cannot fill the history.
MAX_LOG_ARGUMENT_CHARS = 200
TOOL_LOG_HEADER = "[Tool log added by the app: the tools you called before this answer, and their outcomes.]"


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
    # One line per tool call, such as 'record_analyst_decision({"row_id": 1}) -> recorded'.
    # Store it with the answer: later turns send it back, so the model knows what it did.
    tool_log: tuple[str, ...] = ()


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


def tool_log_line(name: str, arguments: object, result: Mapping[str, object]) -> str:
    """One action-log line: the call and its outcome (the error, the status, or ok)."""
    if "error" in result:
        outcome = f"error: {result['error']}"
    elif "status" in result:
        outcome = str(result["status"])
    else:
        outcome = "ok"
    if isinstance(arguments, Mapping):
        shown = json.dumps(dict(arguments), ensure_ascii=False, default=str)
    else:
        shown = str(arguments)
    if len(shown) > MAX_LOG_ARGUMENT_CHARS:
        shown = shown[: MAX_LOG_ARGUMENT_CHARS - 3] + "..."
    return f"{name}({shown}) -> {outcome}"


def history_text(message: Mapping[str, Any]) -> str:
    """The text sent for an earlier message. An answer with a tool log gets the log first,
    because the tools ran before the answer was written."""
    log = message.get("tool_log")
    if message["role"] != "assistant" or not log:
        return message["content"]
    lines = "\n".join(f"- {line}" for line in log)
    return f"{TOOL_LOG_HEADER}\n{lines}\n\n{message['content']}"


def run_chat_turn(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[ChatTool],
    *,
    selected_alert_id: int | None = None,
    session_id: str | None = None,
) -> ChatResult:
    """Answer one user turn, letting the model chain tools for several rounds.

    Each call is one trace, linked to its conversation through session_id.
    """
    last = messages[-1] if messages else None
    question = last.get("content") if isinstance(last, Mapping) else None
    with tracing.request_trace("chat-turn", session_id=session_id, input=question) as trace:
        trace.update(metadata={"selected_alert_id": selected_alert_id})
        result = _run_chat_turn(messages, tools, selected_alert_id=selected_alert_id)
        trace.update(
            output=result.text,
            metadata={
                "outcome": "answered",
                "tools_used": list(result.tools_used),
                "tool_log": list(result.tool_log),
            },
        )
        return result


def _run_chat_turn(
    messages: Sequence[Mapping[str, Any]],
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
        log = message.get("tool_log")
        if log is not None and (
            not isinstance(log, (list, tuple)) or not all(isinstance(line, str) for line in log)
        ):
            raise ValueError("A message's tool_log must be a list of text lines.")

    system_prompt = CHAT_SYSTEM_PROMPT
    if selected_alert_id is not None:
        system_prompt += (
            f"\nThe analyst selected alert row_id={selected_alert_id}. "
            "Use this ID when a review tool call is appropriate."
        )

    return run_tool_loop(
        messages, tools, system_prompt,
        cache_instructions=config.PROMPT_CACHING, model=config.CHAT_MODEL,
    )


def run_tool_loop(
    messages,
    tools,
    system_prompt: str,
    *,
    cache_history: bool = False,
    cache_instructions: bool = False,
    model: str | None = None,
) -> ChatResult:
    """Let the provider choose tools, using only the list supplied by the caller.

    model defaults to config.MODEL, which the prosecution and defense investigations use.
    The assistant chat passes config.CHAT_MODEL.
    With Anthropic, cache_history caches the whole request and cache_instructions only the
    tool descriptions and system prompt. The chat uses the second: it drops tool results
    after each answer, so caching a large one can cost more than it saves.
    """
    model = model or config.MODEL
    if not config.API_KEY:
        raise ChatAgentError(f"{config.KEY_NAME} is empty. Add it to the project .env file.")
    if config.PROVIDER == "google":
        return _run_google_turn(messages, tools, system_prompt, model=model)
    if config.PROVIDER == "anthropic":
        return _run_anthropic_turn(
            messages, tools, system_prompt, model=model,
            cache_history=cache_history, cache_instructions=cache_instructions,
        )
    raise ChatAgentError(f"Unsupported provider: {config.PROVIDER!r}.")


def _run_google_turn(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[ChatTool],
    system_prompt: str,
    *,
    model: str | None = None,
) -> ChatResult:
    model = model or config.MODEL
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.API_KEY)
    contents = [
        types.Content(
            role="model" if message["role"] == "assistant" else "user",
            parts=[types.Part(text=history_text(message))],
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
    tool_log: list[str] = []

    for tool_call_count in range(MAX_TOOL_ROUNDS_PER_TURN + 1):
        with tracing.observation(
            "chat-model-call",
            as_type="generation",
            model=model,
            input=tracing.to_jsonable(contents),
        ) as generation:
            try:
                request_config = types.GenerateContentConfig.model_validate(
                    {
                        "system_instruction": system_prompt,
                        "tools": tool_config
                        if tool_call_count < MAX_TOOL_ROUNDS_PER_TURN
                        else None,
                    }
                )
                response = client.models.generate_content(
                    model=model,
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
            return ChatResult(answer, tuple(tools_used), tuple(tool_log))
        if tool_call_count == MAX_TOOL_ROUNDS_PER_TURN:
            raise ChatAgentError("The model requested another tool after the per-turn limit.")
        if content is None:
            raise ChatAgentError("The Google model returned a tool call without message content.")

        contents.append(content)
        # Run every tool the model asked for, and send all results back together.
        result_parts = []
        for function_call in function_calls:
            if not function_call.name:
                raise ChatAgentError("The Google model returned a tool call without a name.")
            result = execute_tool(function_call.name, function_call.args, tools)
            tools_used.append(function_call.name)
            tool_log.append(tool_log_line(function_call.name, function_call.args, result))
            result_parts.append(
                types.Part.from_function_response(name=function_call.name, response=result)
            )
        contents.append(types.Content(role="user", parts=result_parts))

    raise ChatAgentError("The model did not complete the chat turn.")


def _run_anthropic_turn(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[ChatTool],
    system_prompt: str,
    *,
    model: str | None = None,
    cache_history: bool = False,
    cache_instructions: bool = False,
) -> ChatResult:
    model = model or config.MODEL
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
    # Claude can reuse the unchanged beginning of the conversation for five
    # minutes. We still send every message and let the agent choose each tool.
    cache_options = {"cache_control": {"type": "ephemeral", "ttl": "5m"}} if cache_history else {}
    # Tools come before the system prompt in a request, so this mark caches both.
    system: str | list[TextBlockParam] = system_prompt
    if cache_instructions:
        system = [
            TextBlockParam(
                type="text", text=system_prompt,
                cache_control={"type": "ephemeral", "ttl": "5m"},
            )
        ]
    conversation: list[MessageParam] = []
    for message in messages:
        if message["role"] == "assistant":
            conversation.append(
                AssistantMessageParam(role="assistant", content=history_text(message))
            )
        else:
            conversation.append(UserMessageParam(role="user", content=message["content"]))
    tool_specs: list[ToolParam] = [
        ToolParam(name=tool.name, description=tool.description, input_schema=tool.parameters)
        for tool in tools
    ]
    tools_used: list[str] = []
    tool_log: list[str] = []

    for tool_call_count in range(MAX_TOOL_ROUNDS_PER_TURN + 1):
        with tracing.observation(
            "chat-model-call",
            as_type="generation",
            model=model,
            input=tracing.to_jsonable(conversation),
        ) as generation:
            try:
                response = client.messages.create(
                    model=model,
                    max_tokens=config.ANTHROPIC_MAX_TOKENS,
                    system=system,
                    messages=conversation,
                    tools=tool_specs if tool_call_count < MAX_TOOL_ROUNDS_PER_TURN else [],
                    **cache_options,
                )
            except anthropic.APIError as error:
                raise ChatAgentError(f"The Anthropic model request failed: {error}") from error
            generation.update(
                output=tracing.to_jsonable(response.content),
                usage_details=tracing.anthropic_usage(response),
                metadata={
                    "stop_reason": response.stop_reason,
                    "cache_requested": cache_history or cache_instructions,
                },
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
            return ChatResult(answer, tuple(tools_used), tuple(tool_log))
        if tool_call_count == MAX_TOOL_ROUNDS_PER_TURN:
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
        # Run every tool the model asked for, and send all results back together.
        results: list[ToolResultBlockParam] = []
        for tool_use in tool_uses:
            result = execute_tool(tool_use.name, tool_use.input, tools)
            tools_used.append(tool_use.name)
            tool_log.append(tool_log_line(tool_use.name, tool_use.input, result))
            results.append(
                ToolResultBlockParam(
                    type="tool_result",
                    tool_use_id=tool_use.id,
                    content=json.dumps(result, ensure_ascii=False),
                )
            )
        conversation.append(UserMessageParam(role="user", content=results))

    raise ChatAgentError("The model did not complete the chat turn.")
