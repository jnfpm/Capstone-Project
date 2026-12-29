"""Application tools available to the CLEAR chat assistant."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
from anthropic import APIError as AnthropicAPIError
from google.genai.errors import APIError as GoogleAPIError

from agents import config
from agents.chat_agent import ChatTool, ToolExecutionError
from agents.decisions import (
    DECISION_VALUES,
    MAX_NOTE_LENGTH,
    latest_decision,
    record_decision,
)
from agents.prompts import LEGAL_QUERY_ADVICE
from agents.regulation_retriever import retrieve_regulations
from agents.store import STORE_ERRORS, Store

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# The model's test alerts, without ground truth; scripts/export_serving_files.py writes it.
ALERTS_PATH = PROJECT_ROOT / "aml" / "serving" / "alerts.parquet"
MAX_REGULATION_RESULTS = 10  # Keep tool results small enough for the model's context.
MAX_PASSAGE_PREVIEW = (
    600  # Shorten legal passages in alert details; search_regulations gives full text.
)
MAX_CACHED_ALERTS = 32  # Bound memory used by cached cases and reviews.

# Shared by every conversation in this process and cleared when the app restarts.
_CASE_CACHE: OrderedDict = OrderedDict()
_REVIEW_CACHE: OrderedDict = OrderedDict()


def _list_alerts(arguments: dict[str, object]) -> dict[str, object]:
    limit = arguments.get("limit", 5)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
        raise ToolExecutionError("limit must be an integer between 1 and 20.")
    if not ALERTS_PATH.is_file():
        raise ToolExecutionError(f"Saved test alerts are missing: {ALERTS_PATH}.")

    try:
        alerts = pd.read_parquet(ALERTS_PATH, columns=["row_id", "Timestamp", "score"])
    except (OSError, ValueError) as error:
        raise ToolExecutionError(f"Could not read the saved test alerts: {error}") from error

    alerts = alerts.sort_values(["Timestamp", "score"], ascending=[True, False]).head(limit)
    return {
        "alerts": [
            {
                "row_id": int(row.row_id),
                "timestamp": row.Timestamp.isoformat(),
                "score": float(row.score),
            }
            for row in alerts.itertuples(index=False)
        ]
    }


def _row_id(arguments: dict[str, object]) -> int:
    row_id = arguments.get("row_id")
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise ToolExecutionError("row_id must be an integer.")
    return row_id


def _remember(cache: OrderedDict, key: int, value: object) -> None:
    """Keep a value, dropping the oldest one when the cache is full."""
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > MAX_CACHED_ALERTS:
        cache.popitem(last=False)


def _cached_alert_case(row_id: int, store: Store):
    """Build an alert's case once per process; failures are not cached."""
    if row_id in _CASE_CACHE:
        return _CASE_CACHE[row_id]
    from agents.service import build_alert_case

    try:
        case = build_alert_case(row_id, store=store)
    except (*STORE_ERRORS, ImportError, LookupError, RuntimeError, ValueError) as error:
        raise ToolExecutionError(str(error)) from error
    _remember(_CASE_CACHE, row_id, case)
    return case


def _get_alert_details(store: Store, arguments: dict[str, object]) -> dict[str, object]:
    row_id = _row_id(arguments)
    case = _cached_alert_case(row_id, store)
    evidence = []
    for item in case.context.evidence:
        description = item.description
        truncated = item.source == "regulation" and len(description) > MAX_PASSAGE_PREVIEW
        evidence.append(
            {
                "id": item.id,
                "source": item.source,
                "reference": item.reference,
                "description": description[:MAX_PASSAGE_PREVIEW] if truncated else description,
                "truncated": truncated,
            }
        )
    try:
        current = latest_decision(row_id, store)
    except STORE_ERRORS as error:
        raise ToolExecutionError(f"Could not read analyst decisions: {error}") from error
    return {
        "alert_id": case.alert_id,
        "timestamp": case.timestamp.isoformat(),
        "score": case.score,
        "model_reasons": list(case.reasons),
        "evidence": evidence,
        "current_decision": asdict(current) if current else None,
        "review_available": row_id in _REVIEW_CACHE,
    }


def _cited_evidence(result):
    context = result.debate.context
    if context is None:
        return []
    findings = [*result.debate.prosecution.findings, *result.debate.defense.findings]
    if result.defense_reply:
        findings.extend(result.defense_reply.replies)
    if result.mediation:
        findings.extend(result.mediation.findings)
    ids = {key for finding in findings for key in finding.evidence_ids}
    return [asdict(item) for item in context.evidence if item.id in ids]


def _review_alert(store: Store, arguments: dict[str, object]) -> dict[str, object]:
    row_id = _row_id(arguments)
    result = _REVIEW_CACHE.get(row_id)
    from_cache = result is not None
    if result is None:
        from agents.service import review_alert

        try:
            result = review_alert(row_id, store=store)
        except (
            *STORE_ERRORS,
            AnthropicAPIError,
            GoogleAPIError,
            ImportError,
            LookupError,
            RuntimeError,
            ValueError,
        ) as error:
            raise ToolExecutionError(str(error)) from error
        # An incomplete review (the debate or the mediator failed) is returned but
        # not saved, so asking again runs it again. Saving it would serve a review
        # with no mediator assessment as if it were finished.
        if result.mediation is not None:
            _remember(_REVIEW_CACHE, row_id, result)

    debate = result.debate
    complete = result.mediation is not None
    return {
        "alert_id": result.alert_id,
        "from_cache": from_cache,
        # Tell the agent plainly when there is no assessment, and why, so a
        # partial review is never presented as complete.
        "review_complete": complete,
        "stop_reason": debate.stop_reason,
        "failed_stage": debate.failed_stage,
        "rounds_completed": debate.rounds_completed,
        "incomplete_note": None if complete else (
            f"The review stopped at {debate.failed_stage or 'the debate'} and has no mediator "
            "assessment. It is incomplete: the reports and turns shown are the valid ones. "
            "It was not saved, so asking again runs a new review (more model calls)."
        ),
        # Keep new citations readable even when the review comes from cache.
        "cited_evidence": _cited_evidence(result),
        "score": result.score,
        "model_reasons": list(result.reasons),
        "prosecution": [
            {"claim": finding.claim, "evidence_ids": finding.evidence_ids}
            for finding in result.debate.prosecution.findings
        ],
        "defense": [
            {"claim": finding.claim, "evidence_ids": finding.evidence_ids}
            for finding in result.debate.defense.findings
        ],
        "defense_reply": (
            [
                {
                    "prosecution_finding": reply.prosecution_finding,
                    "position": reply.position,
                    "claim": reply.claim,
                    "evidence_ids": reply.evidence_ids,
                }
                for reply in result.defense_reply.replies
            ]
            if result.defense_reply is not None
            else []
        ),
        "mediation": (
            [
                {
                    "prosecution_finding": finding.prosecution_finding,
                    "outcome": finding.outcome,
                    "assessment": finding.assessment,
                    "debate": finding.debate,
                    "evidence_ids": finding.evidence_ids,
                    "open_questions": finding.open_questions,
                }
                for finding in result.mediation.findings
            ]
            if result.mediation is not None
            else []
        ),
        "mediation_open_questions": (
            result.mediation.open_questions if result.mediation is not None else []
        ),
        "mediation_summary": result.mediation.summary if result.mediation is not None else None,
    }


def _record_analyst_decision(store: Store, arguments: dict[str, object]) -> dict[str, object]:
    row_id = _row_id(arguments)
    decision = arguments.get("decision")
    if decision not in DECISION_VALUES:
        raise ToolExecutionError(f"decision must be one of: {', '.join(DECISION_VALUES)}.")
    note = arguments.get("note", "")
    if not isinstance(note, str) or len(note) > MAX_NOTE_LENGTH:
        raise ToolExecutionError(f"note must be text of at most {MAX_NOTE_LENGTH} characters.")
    confirm_change = arguments.get("confirm_change", False)
    if not isinstance(confirm_change, bool):
        raise ToolExecutionError("confirm_change must be true or false.")

    try:
        current = latest_decision(row_id, store)
        if current is not None and not confirm_change:
            return {
                "status": "confirmation_required",
                "current_decision": asdict(current),
                "message": (
                    "This alert already has a decision. Ask the analyst whether to replace it, "
                    "and call again with confirm_change=true only if they agree."
                ),
            }
        saved = record_decision(row_id, str(decision), note, store)
    except STORE_ERRORS as error:
        raise ToolExecutionError(f"Could not save the decision: {error}") from error
    return {
        "status": "recorded",
        "decision": asdict(saved),
        "previous_decision": asdict(current) if current else None,
    }


def _search_regulations(arguments: dict[str, object]) -> dict[str, object]:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolExecutionError(
            "query must be non-empty text, for example 'suspicious transaction reporting'."
        )
    max_results = arguments.get("max_results", MAX_REGULATION_RESULTS)
    if (
        isinstance(max_results, bool)
        or not isinstance(max_results, int)
        or not 1 <= max_results <= MAX_REGULATION_RESULTS
    ):
        raise ToolExecutionError(
            f"max_results must be an integer between 1 and {MAX_REGULATION_RESULTS}."
        )
    case_date_text = arguments.get("case_date")
    case_date = None
    if case_date_text is not None:
        try:
            case_date = date.fromisoformat(str(case_date_text))
        except ValueError as error:
            raise ToolExecutionError(
                f"case_date must use the format YYYY-MM-DD, not {case_date_text!r}."
            ) from error

    try:
        result = retrieve_regulations(query, max_results=max_results, case_date=case_date)
    except (OSError, ValueError) as error:
        raise ToolExecutionError(f"Regulation search failed: {error}") from error

    return {
        "query": query,
        "case_date": case_date.isoformat() if case_date else None,
        "topics": list(result.query_topics),
        "coverage_note": result.coverage_note,
        "passages": [
            {
                "evidence_id": passage.evidence_id,
                "title": passage.title,
                "article": passage.article,
                "version": passage.version,
                "applies_from": passage.applies_from,
                "case_date_status": passage.temporal_status,
                "url": passage.url,
                "text": passage.text,
                **({"matched_by": passage.matched_by} if passage.matched_by else {}),
            }
            for passage in result.passages
        ],
    }


def make_chat_tools(store: Store) -> tuple[ChatTool, ...]:
    """The assistant's tools, reading and writing the data in this store. The app makes them
    once per browser tab, with that tab's store."""
    return (
        ChatTool(
            name="list_alerts",
            description="List eligible saved test alerts. This reads local data and makes no model calls.",
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20}},
                "required": ["limit"],
                "additionalProperties": False,
            },
            execute=_list_alerts,
        ),
        ChatTool(
            name="get_alert_details",
            description=(
                "Show one alert's model score, the model's reasons, the alert transaction, related "
                "transactions from the previous 48 hours, matched regulation excerpts, and the "
                "analyst's current decision. Makes no model calls: use it before review_alert "
                "to answer questions about what an alert contains."
            ),
            parameters={
                "type": "object",
                "properties": {"row_id": {"type": "integer"}},
                "required": ["row_id"],
                "additionalProperties": False,
            },
            execute=lambda arguments: _get_alert_details(store, arguments),
        ),
        ChatTool(
            name="review_alert",
            description=(
                "Run the full prosecution, defense, two-round debate and mediator review for one "
                "alert row_id. The first review of an alert can make up to 24 additional model "
                "calls; later calls for the same alert return the saved review (from_cache=true) "
                "at no cost. If review_complete is false, there is no mediator assessment: say "
                "so and explain incomplete_note."
            ),
            parameters={
                "type": "object",
                "properties": {"row_id": {"type": "integer"}},
                "required": ["row_id"],
                "additionalProperties": False,
            },
            execute=lambda arguments: _review_alert(store, arguments),
        ),
        ChatTool(
            name="search_regulations",
            description=(
                "Search the saved EU AML legislation and EBA guidelines for passages matching a "
                "query. Pass case_date (YYYY-MM-DD) to exclude versions dated after the case and "
                "rules not yet applicable on that date. "
                + (
                    "Passages are matched by keyword and by similar meaning"
                    if config.REGULATION_SEARCH == "hybrid"
                    else "Keyword search only"
                )
                + ", not legal advice. Reads local files and makes no API calls. "
                + LEGAL_QUERY_ADVICE
                + " One search often misses the rule. For a legal question, search two or three "
                "times with different legal terms before you answer, and cite the article."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "case_date": {"type": "string", "description": "Alert date as YYYY-MM-DD."},
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_REGULATION_RESULTS,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            execute=_search_regulations,
        ),
        ChatTool(
            name="record_analyst_decision",
            description=(
                "Save the analyst's decision on an alert: escalate, dismiss, or needs_more_info, "
                "with an optional note. Call it only when the analyst explicitly states a decision; "
                "never decide for them. If the alert already has a decision, the result asks for "
                "confirmation: ask the analyst, then call again with confirm_change=true only if "
                "they agree. Earlier decisions are kept as history."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "row_id": {"type": "integer"},
                    "decision": {"type": "string", "enum": list(DECISION_VALUES)},
                    "note": {"type": "string", "maxLength": MAX_NOTE_LENGTH},
                    "confirm_change": {"type": "boolean"},
                },
                "required": ["row_id", "decision"],
                "additionalProperties": False,
            },
            execute=lambda arguments: _record_analyst_decision(store, arguments),
        ),
    )
