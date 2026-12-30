"""Tracing for CLEAR, through Langfuse.

Only this module talks to Langfuse; other modules use observation(),
request_trace() and flush(). Tracing stays off until the application entry
point calls enable(), so offline tests and scripts send nothing even when
Langfuse keys are present in .env.

Policy (docs/TRACING.md): prompts and responses are recorded unless
TRACE_CONTENT=false, and traces are kept for 30 days.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from clear import config

HIDDEN = "[hidden: TRACE_CONTENT=false]"
_client: Any = None  # The Langfuse client once enable() succeeds; None means tracing is off.


class Observation:
    """One span or generation. Does nothing when tracing is off."""

    def __init__(self, inner: Any = None) -> None:
        self._inner = inner

    def update(self, **attributes: Any) -> None:
        if self._inner is not None:
            self._inner.update(**_apply_content_policy(attributes))

    @property
    def trace_id(self) -> str | None:
        """The Langfuse trace ID, or None when tracing is off."""
        return getattr(self._inner, "trace_id", None)


def _apply_content_policy(attributes: dict[str, Any]) -> dict[str, Any]:
    """Replace prompts and responses when TRACE_CONTENT is false."""
    if config.TRACE_CONTENT:
        return attributes
    return {
        key: HIDDEN if key in ("input", "output") and value is not None else value
        for key, value in attributes.items()
    }


def enable() -> bool:
    """Start sending traces if Langfuse keys are configured; return whether tracing is on."""
    global _client
    if _client is None and config.LANGFUSE_PUBLIC_KEY and config.LANGFUSE_SECRET_KEY:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=config.LANGFUSE_PUBLIC_KEY,
            secret_key=config.LANGFUSE_SECRET_KEY,
            base_url=config.LANGFUSE_BASE_URL,
        )
    return _client is not None


def is_enabled() -> bool:
    return _client is not None


@contextmanager
def observation(name: str, *, as_type: str = "span", **attributes: Any) -> Iterator[Observation]:
    """Record one step as a span ("span", "tool", "generation", ...).

    An exception leaving the block marks the step as an ERROR and is re-raised.
    """
    if _client is None:
        yield Observation()
        return
    with _client.start_as_current_observation(
        name=name, as_type=as_type, **_apply_content_policy(attributes)
    ) as inner:
        step = Observation(inner)
        try:
            yield step
        except Exception as error:
            step.update(level="ERROR", status_message=f"{type(error).__name__}: {error}")
            raise


@contextmanager
def request_trace(name: str, *, session_id: str | None, input: Any) -> Iterator[Observation]:
    """Start the one trace for a user request, linked to its conversation."""
    if _client is None:
        yield Observation()
        return
    from langfuse import propagate_attributes

    with observation(name, input=input) as root, propagate_attributes(
        session_id=session_id, trace_name=name
    ):
        yield root


def flush() -> None:
    """Send queued traces now, so none are lost if the app is stopped."""
    if _client is not None:
        _client.flush()


def to_jsonable(value: Any) -> Any:
    """Turn provider SDK objects into data a trace can store."""
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(exclude_none=True)
        except Exception:  # A trace must never break the request it describes.
            pass
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (dict, str, int, float, bool)) or value is None:
        return value
    return str(value)


def anthropic_usage(response: Any) -> dict[str, int]:
    """Token counts from an Anthropic response, if present."""
    usage = getattr(response, "usage", None)
    # Anthropic reports three separate input counts. Langfuse adds them up,
    # so the regular input field must exclude cache reads and writes.
    counts = {
        "input": getattr(usage, "input_tokens", None),
        "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
        "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        "output": getattr(usage, "output_tokens", None),
    }
    return {key: value for key, value in counts.items() if isinstance(value, int)}


def google_usage(response: Any) -> dict[str, int]:
    """Token counts from a Google response, if present."""
    usage = getattr(response, "usage_metadata", None)
    counts = {
        "input": getattr(usage, "prompt_token_count", None),
        "output": getattr(usage, "candidates_token_count", None),
    }
    return {key: value for key, value in counts.items() if isinstance(value, int)}
