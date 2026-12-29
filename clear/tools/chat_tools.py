"""Application tools available to the CLEAR chat assistant."""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
from anthropic import APIError as AnthropicAPIError
from google.genai.errors import APIError as GoogleAPIError

from clear import config
from clear.agents.chat_agent import ChatTool, ToolExecutionError
from clear.decisions import (
    DECISION_VALUES,
    AnalystDecision,
    MAX_NOTE_LENGTH,
    latest_decision,
    record_decision,
)
from clear.feature_definitions import reason_definitions
from clear.regulation_retriever import (
    DEFAULT_LEGISLATIONS_DIR,
    DOCUMENTS,
    _load_document_blocks,
    _split_passages,
    retrieve_regulations,
)
from clear.store import STORE_ERRORS, Store

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The model's test alerts, without ground truth; scripts/export_runtime_data.py writes it.
ALERTS_PATH = PROJECT_ROOT / "modelling" / "runtime_data" / "alerts.parquet"
# The test split's transaction metadata: list_alerts takes each alert's amount_usd from it.
ALERT_META_PATH = PROJECT_ROOT / "modelling" / "runtime_data" / "test_meta.parquet"
# list_alerts sort fields: the column each one sorts, and its default order.
ALERT_SORTS = {"date": ("Timestamp", "asc"), "score": ("score", "desc"), "amount": ("amount_usd", "desc")}
MAX_REGULATION_RESULTS = 10  # Keep tool results small enough for the model's context.
MAX_PASSAGE_PREVIEW = (
    600  # Shorten legal passages in alert details; search_regulations gives full text.
)
# search_regulations returns each hit's whole article up to this size. A longer article keeps
# its opening paragraph and the matched paragraphs, so a list item is never shown without the
# sentence that introduces it.
MAX_ARTICLE_CHARS = 4000
MAX_LISTED_DECISIONS = 50  # Most alerts list_my_decisions returns in one call.
MAX_CACHED_ALERTS = 32  # Bound memory used by cached cases.
# The debate's two successful endings (clear/orchestrator.py); any other ending is incomplete.
COMPLETE_STOP_REASONS = ("max_rounds_reached", "no_pending_objections")

# Built cases, shared by every conversation in this process and cleared when the app restarts.
# The assistant's reviews are not kept here: completed ones are saved in the store, which
# outlives a restart.
_CASE_CACHE: OrderedDict = OrderedDict()
# Reviews run from the case page (run_review, saved_review), kept until the app restarts.
# saved_review and run_review used this name without defining it.
_REVIEW_CACHE: OrderedDict = OrderedDict()


def _list_alerts(arguments: dict[str, object]) -> dict[str, object]:
    limit = arguments.get("limit", 5)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
        raise ToolExecutionError("limit must be an integer between 1 and 20.")
    sort_by = arguments.get("sort_by", "date")
    if sort_by not in ALERT_SORTS:
        raise ToolExecutionError(f"sort_by must be one of: {', '.join(ALERT_SORTS)}.")
    column, default_order = ALERT_SORTS[sort_by]
    order = arguments.get("order", default_order)
    if order not in ("asc", "desc"):
        raise ToolExecutionError("order must be 'asc' or 'desc'.")
    for path, name in ((ALERTS_PATH, "Saved test alerts"), (ALERT_META_PATH, "Alert amounts")):
        if not path.is_file():
            raise ToolExecutionError(f"{name} are missing: {path}.")

    try:
        alerts = pd.read_parquet(ALERTS_PATH, columns=["row_id", "Timestamp", "score"])
        amounts = pd.read_parquet(
            ALERT_META_PATH,
            columns=["row_id", "amount_usd"],
            filters=[("row_id", "in", alerts["row_id"].tolist())],
        )
    except (OSError, ValueError) as error:
        raise ToolExecutionError(f"Could not read the saved test alerts: {error}") from error

    alerts = alerts.merge(amounts, on="row_id", how="left")
    # Ties keep a stable order: the earlier alert first, then the higher score.
    keys = [column, *(key for key in ("Timestamp", "score") if key != column)]
    ascending = [order == "asc", *(key == "Timestamp" for key in keys[1:])]
    total = len(alerts)
    alerts = alerts.sort_values(keys, ascending=ascending, na_position="last").head(limit)
    return {
        "sort_by": sort_by,
        "order": order,
        "total_alerts": total,
        "alerts": [
            {
                "row_id": int(row.row_id),
                "timestamp": row.Timestamp.isoformat(),
                "score": float(row.score),
                "amount_usd": None if pd.isna(row.amount_usd) else round(float(row.amount_usd), 2),
            }
            for row in alerts.itertuples(index=False)
        ],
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
    from clear.service import build_alert_case

    try:
        case = build_alert_case(row_id, store=store)
    except (*STORE_ERRORS, ImportError, LookupError, RuntimeError, ValueError) as error:
        raise ToolExecutionError(str(error)) from error
    _remember(_CASE_CACHE, row_id, case)
    return case


def alert_case(row_id: int, store: Store):
    """An alert's case without model calls, shared by the assistant and the case page.

    Raises ToolExecutionError when the alert or its data cannot be loaded.
    """
    return _cached_alert_case(row_id, store)


def saved_review(row_id: int):
    """The review already run for this alert in this app, or None. Never calls a model."""
    return _REVIEW_CACHE.get(row_id)


def run_review(row_id: int, store: Store):
    """Run the prosecution/defense/mediator review once and keep it for both the assistant
    and the case page. Makes model calls only when no saved review exists.

    Raises ToolExecutionError when the review cannot be completed.
    """
    result = _REVIEW_CACHE.get(row_id)
    if result is not None:
        return result
    from clear.service import review_alert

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
    # Keep only a review with a mediator assessment. An incomplete one (a debate turn or
    # the mediator failed twice, as in test run 4208632 v2) would otherwise be shown again
    # as if it were finished.
    if result.mediation is not None:
        _remember(_REVIEW_CACHE, row_id, result)
    return result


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
        saved_review = store.latest_review(row_id)
    except STORE_ERRORS as error:
        raise ToolExecutionError(
            f"Could not read the alert's decision or review: {error}"
        ) from error
    return {
        "alert_id": case.alert_id,
        "timestamp": case.timestamp.isoformat(),
        "score": case.score,
        "model_reasons": list(case.reasons),
        # What each feature named in model_reasons means (clear/feature_definitions.py).
        "reason_definitions": reason_definitions(case.reasons),
        "evidence": evidence,
        "current_decision": asdict(current) if current else None,
        # True when a completed prosecution/defense review is saved; get_review returns it.
        # False only means none is saved: review_alert can still run one.
        "saved_review": saved_review is not None,
    }


def _replies(turn) -> list[dict[str, object]]:
    """A debate turn's replies, or an empty list for a turn that did not happen."""
    return [asdict(reply) for reply in turn.replies] if turn is not None else []


def _cited_evidence(result) -> list[dict[str, object]]:
    """Every evidence item that any turn cites, so the analyst can check it in the review."""
    debate = result.debate
    if debate.context is None:
        return []
    findings = [*debate.prosecution.findings, *debate.defense.findings]
    for turn in (debate.defense_reply, debate.prosecution_rebuttal, debate.defense_response):
        if turn is not None:
            findings.extend(turn.replies)
    if result.mediation is not None:
        findings.extend(result.mediation.findings)
    ids = {key for finding in findings for key in finding.evidence_ids}
    return [asdict(item) for item in debate.context.evidence if item.id in ids]


def _review_document(row_id: int, result) -> dict[str, object]:
    """One review as a JSON-ready document: what the assistant reads and what the store keeps.

    A review is complete only when the debate ended in one of its two successful ways and the
    mediator assessed it. Otherwise it keeps the turns that passed validation, says where the
    debate stopped and is never saved (B2 design: "mark the debate incomplete").
    """
    debate = result.debate
    complete = debate.stop_reason in COMPLETE_STOP_REASONS and result.mediation is not None
    return {
        "row_id": row_id,
        "alert_id": result.alert_id,
        "reviewed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": config.PROVIDER,
        "model": config.MODEL,
        "complete": complete,
        "rounds_completed": debate.rounds_completed,
        "stop_reason": debate.stop_reason,
        "failed_stage": debate.failed_stage,
        "score": float(result.score),
        "model_reasons": [str(reason) for reason in result.reasons],
        "prosecution": [asdict(finding) for finding in debate.prosecution.findings],
        "defense": [asdict(finding) for finding in debate.defense.findings],
        "defense_reply": _replies(debate.defense_reply),
        "prosecution_rebuttal": _replies(debate.prosecution_rebuttal),
        "defense_response": _replies(debate.defense_response),
        "mediation": (
            [asdict(finding) for finding in result.mediation.findings]
            if result.mediation is not None
            else []
        ),
        # Questions for the whole case and the mediator's short case summary.
        "mediation_open_questions": (
            list(result.mediation.open_questions) if result.mediation is not None else []
        ),
        "mediation_summary": result.mediation.summary if result.mediation is not None else None,
        "cited_evidence": _cited_evidence(result),
    }


def _review_alert(store: Store, arguments: dict[str, object]) -> dict[str, object]:
    row_id = _row_id(arguments)
    try:
        saved = store.latest_review(row_id)
    except STORE_ERRORS as error:
        raise ToolExecutionError(f"Could not read saved reviews: {error}") from error
    if saved is not None:  # reviewed before: no model calls
        return {**saved, "from_saved_review": True}

    from clear.service import review_alert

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

    review = _review_document(row_id, result)
    if not review["complete"]:
        return {
            **review,
            "from_saved_review": False,
            "warning": (
                f"The review stopped at {review['failed_stage'] or 'an unknown stage'}, so it "
                "is incomplete and has no mediator assessment. Only the turns that passed "
                "validation are shown. It was not saved; asking again runs a new review."
            ),
        }
    try:
        store.add_review(review)
    except STORE_ERRORS as error:
        # The model calls are already spent: show the review, and say it was not kept.
        return {
            **review,
            "from_saved_review": False,
            "warning": f"The review is complete but could not be saved: {error}",
        }
    return {**review, "from_saved_review": False}


def _get_review(store: Store, arguments: dict[str, object]) -> dict[str, object]:
    row_id = _row_id(arguments)
    try:
        saved = store.latest_review(row_id)
    except STORE_ERRORS as error:
        raise ToolExecutionError(f"Could not read saved reviews: {error}") from error
    if saved is None:
        return {
            "status": "not_reviewed",
            "message": (
                f"Alert {row_id} has no saved review. Ask the analyst before running "
                "review_alert, which makes model calls."
            ),
        }
    return {"status": "found", "review": saved}


def _record_analyst_decision(
    store: Store, current_analyst: Callable[[], str | None], arguments: dict[str, object]) -> dict[str, object]:
    # The name comes from the app's session, never from the model.
    # This prevents the model from recording decisions under another analyst's name.
    analyst = current_analyst()
    if not analyst:
        raise ToolExecutionError(
            "No analyst is signed in, so the decision cannot be saved. Ask the analyst to "
            "sign in to the app first."
        )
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
        saved = record_decision(row_id, str(decision), note, store, analyst=analyst)
    except STORE_ERRORS as error:
        raise ToolExecutionError(f"Could not save the decision: {error}") from error
    except ValueError as error:
        raise ToolExecutionError(f"The decision was not saved: {error}") from error
    return {
        "status": "recorded",
        "decision": asdict(saved),
        "previous_decision": asdict(current) if current else None,
    }


def _list_my_decisions(
    store: Store, current_analyst: Callable[[], str | None], arguments: dict[str, object]
) -> dict[str, object]:
    # Like record_analyst_decision, the name comes from the app's session, never the model.
    analyst = current_analyst()
    if not analyst:
        raise ToolExecutionError(
            "No analyst is signed in, so there are no decisions to list. Ask the analyst to "
            "choose their name in the app first."
        )
    limit = arguments.get("limit", 20)
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= MAX_LISTED_DECISIONS
    ):
        raise ToolExecutionError(f"limit must be an integer between 1 and {MAX_LISTED_DECISIONS}.")

    try:
        history = store.decision_history()  # oldest first, replaced decisions included
    except STORE_ERRORS as error:
        raise ToolExecutionError(f"Could not read analyst decisions: {error}") from error

    # Each alert once, with this analyst's newest decision on it, newest alert first.
    mine: dict[int, AnalystDecision] = {}
    newest_on_alert: dict[int, AnalystDecision] = {}
    for item in history:
        newest_on_alert[item.row_id] = item
        if item.analyst == analyst:
            mine.pop(item.row_id, None)
            mine[item.row_id] = item
    newest_first = list(reversed(mine.values()))
    return {
        "analyst": analyst,
        "total_alerts": len(newest_first),
        "shown": min(limit, len(newest_first)),
        "decisions": [
            {
                "row_id": item.row_id,
                "decision": item.decision,
                "note": item.note,
                "recorded_at": item.recorded_at,
                # False when a later decision, by anyone, replaced this analyst's decision.
                "is_current": newest_on_alert[item.row_id] is item,
                # Who replaced it, with what and when; None while it is still current.
                "replaced_by": (
                    None
                    if newest_on_alert[item.row_id] is item
                    else {
                        "analyst": newest_on_alert[item.row_id].analyst,
                        "decision": newest_on_alert[item.row_id].decision,
                        "recorded_at": newest_on_alert[item.row_id].recorded_at,
                    }
                ),
            }
            for item in newest_first[:limit]
        ],
    }


def _search_regulations(arguments: dict[str, object]) -> dict[str, object]:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolExecutionError(
            "query must be non-empty text, for example 'suspicious transaction reporting'."
        )
    max_results = arguments.get("max_results", 5)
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
        "passages": _whole_articles(result.passages),
    }


@lru_cache(maxsize=None)
def _document_passages(document_key: str) -> tuple[tuple[str, str], ...]:
    """One legal text as (article label, paragraph text) pairs in document order.

    Read once per process: the texts are fixed files in clear/legislations."""
    document = next(item for item in DOCUMENTS if item["key"] == document_key)
    blocks, _ = _load_document_blocks(document, DEFAULT_LEGISLATIONS_DIR)
    return tuple((label, text) for label, _page, text in _split_passages(blocks))


def _base_article(label: str) -> str:
    """'Article 14, paragraph 1, PDF page 3' -> 'Article 14' (non-breaking spaces normalised)."""
    return " ".join(label.split(",")[0].split())


# A heading of the next part of the act. The retriever labels it with the article before it,
# so the article stops there.
_PART_HEADING = re.compile(r"^(SECTION|CHAPTER|TITLE|ANNEX)\b")
# EUR-Lex amendment markers on a line of their own, such as '▼B' or '►M1'.
_AMENDMENT_MARKER = re.compile(r"^[▼►◄]\s*[A-Z]*\d*$")


def _article_around(document_key: str, label: str, excerpt: str) -> tuple[int, int, int] | None:
    """The run of paragraphs with the hit's article around the hit: (start, hit, end).

    Only the paragraphs next to the hit count, so an article number that appears again later
    in the text (in an annex, say) is not merged in. None if the hit cannot be found."""
    passages = _document_passages(document_key)
    prefix = excerpt.removesuffix(" …").strip()[:200]
    hit = next(
        (index for index, (item_label, text) in enumerate(passages)
         if item_label == label and text.strip().startswith(prefix)),
        None,
    )
    if hit is None:
        return None
    article = _base_article(label)
    start = hit
    while start > 0 and _base_article(passages[start - 1][0]) == article:
        start -= 1
    end = hit + 1
    while (end < len(passages) and _base_article(passages[end][0]) == article
           and not _PART_HEADING.match(passages[end][1].strip())):
        end += 1
    return start, hit, end


def _article_text(texts: list[str], start: int, hits: list[int]) -> tuple[str, bool]:
    """The article's text, whole if it fits in MAX_ARTICLE_CHARS, else shortened.

    texts holds the article's paragraphs; start is the article's first paragraph (its title or
    opening) and hits the matched ones, both as positions in texts. Shortened text keeps the
    opening, each matched paragraph, then the paragraphs nearest to each match, those before
    it first, since that is where a list item's introducing sentence is. Gaps show as [...]."""
    whole = "\n".join(texts)
    if len(whole) <= MAX_ARTICLE_CHARS:
        return whole, False
    # Each kept paragraph may be followed by a gap marker: count "\n[…]\n" for it too, so the
    # result fits without cutting the last matched paragraph.
    room = len("\n[…]\n")
    kept = {start, *hits}
    size = sum(len(texts[index]) + room for index in kept)
    nearest = [hit - distance for distance in range(1, len(texts)) for hit in hits]
    nearest += [hit + distance for distance in range(1, len(texts)) for hit in hits]
    for index in nearest:
        if 0 <= index < len(texts) and index not in kept:
            if _AMENDMENT_MARKER.match(texts[index].strip()):
                continue  # a marker alone tells the analyst nothing in a shortened article
            if size + len(texts[index]) + room > MAX_ARTICLE_CHARS:
                continue
            kept.add(index)
            size += len(texts[index]) + room
    parts, previous = [], None
    for index in sorted(kept):
        if previous is not None and index != previous + 1:
            parts.append("[…]")
        parts.append(texts[index])
        previous = index
    if previous != len(texts) - 1:
        parts.append("[…]")
    shown = "\n".join(parts)
    if len(shown) > MAX_ARTICLE_CHARS:
        shown = shown[:MAX_ARTICLE_CHARS].rstrip() + " …"
    return shown, True


def _whole_articles(passages) -> list[dict[str, object]]:
    """Each hit's whole article, once (G3, G4 in the chat evaluation).

    Hits in the same article become one entry that lists every matched paragraph, and an
    article whose text is identical in another document (the 2015/849 directive and its
    consolidated version) is shown once, naming the other under also_in. Recitals ('Preamble')
    stand alone, so they are returned as matched. If an article cannot be rebuilt, the matched
    passage is returned as the retriever gave it."""
    entries: dict[tuple[str, str], dict[str, object]] = {}
    spans: dict[tuple[str, str], tuple[int, int]] = {}
    hits: dict[tuple[str, str], list[int]] = {}
    for passage in passages:
        article = _base_article(passage.article)
        found = None
        if article != "Preamble":
            try:
                found = _article_around(passage.document_key, passage.article, passage.text)
            except (OSError, StopIteration):
                found = None
        key = (passage.document_key, article if found else passage.evidence_id)
        if key not in entries:
            entries[key] = {
                "evidence_ids": [],
                "title": passage.title,
                "article": article if found else " ".join(passage.article.split()),
                "matched_paragraphs": [],
                "version": passage.version,
                "applies_from": passage.applies_from,
                "case_date_status": passage.temporal_status,
                "url": passage.url,
                "text": passage.text,
                "shortened": passage.text.endswith(" …"),
                "also_in": [],
            }
            hits[key] = []
            if found:
                spans[key] = (found[0], found[2])
        entries[key]["evidence_ids"].append(passage.evidence_id)
        entries[key]["matched_paragraphs"].append(" ".join(passage.article.split()))
        if found:
            hits[key].append(found[1])

    shown: dict[str, dict[str, object]] = {}
    for key, entry in entries.items():
        if key in spans:
            start, end = spans[key]
            texts = [text for _label, text in _document_passages(key[0])[start:end]]
            entry["text"], entry["shortened"] = _article_text(
                texts, 0, [hit - start for hit in hits[key]]
            )
        same = shown.get(entry["text"])
        if same is not None:  # the same article in another version of the act
            same["also_in"].append(entry["title"])
            same["evidence_ids"].extend(entry["evidence_ids"])
            continue
        shown[entry["text"]] = entry
    return list(shown.values())


def make_chat_tools(
    store: Store, current_analyst: Callable[[], str | None] = lambda: None
) -> tuple[ChatTool, ...]:
    """The assistant's tools, reading and writing the data in this store. The app makes them
    once per browser tab, with that tab's store.

    current_analyst returns the signed-in analyst's name, or None. It is a function, not a
    name, because the tools outlive a sign-in: it is asked each time a decision is saved.
    Without a signed-in analyst, record_analyst_decision returns an error and saves nothing.
    """
    return (
        ChatTool(
            name="list_alerts",
            description=(
                "List eligible saved test alerts with row_id, timestamp, model score and "
                "amount_usd; total_alerts counts all eligible alerts. sort_by chooses the order: date (default, oldest first), score "
                "(default highest first, for the riskiest alerts) or amount (default largest "
                "transfer first). order overrides the direction: asc or desc. Amounts are in USD. "
                "At most 20 alerts per call. Reads local data and makes no model calls."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                    "sort_by": {"type": "string", "enum": list(ALERT_SORTS)},
                    "order": {"type": "string", "enum": ["asc", "desc"]},
                },
                "required": ["limit"],
                "additionalProperties": False,
            },
            execute=_list_alerts,
        ),
        ChatTool(
            name="get_alert_details",
            description=(
                "Show one alert's model score, the model's reasons with a definition of each "
                "feature they name (reason_definitions), the alert transaction, related "
                "transactions from the previous 48 hours, matched regulation excerpts, and the "
                "analyst's current decision. saved_review is true when a completed review is "
                "saved (read it with get_review); false only means none is saved yet. Makes no "
                "model calls: use it before review_alert to answer questions about what an "
                "alert contains."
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
                "Run the full review of one alert row_id: independent prosecution and defense "
                "reports, a two-round debate and the mediator's assessment. The first review of "
                "an alert can make up to 18 additional model calls (more if a rejected debate "
                "turn or mediator answer is asked again) and is saved when complete; "
                "later calls return the saved review (from_saved_review=true) at no cost. If "
                "complete is false, tell the analyst the review is incomplete and why."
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
            name="get_review",
            description=(
                "Read the saved review of one alert row_id: the reports, the debate, the "
                "mediator's assessment and the evidence they cite, with when and with which "
                "model it was made. Use it to answer questions about a review already done. "
                "Makes no model calls and never starts a review."
            ),
            parameters={
                "type": "object",
                "properties": {"row_id": {"type": "integer"}},
                "required": ["row_id"],
                "additionalProperties": False,
            },
            execute=lambda arguments: _get_review(store, arguments),
        ),
        ChatTool(
            name="search_regulations",
            description=(
                "Search the saved EU AML legislation and EBA guidelines for passages matching a "
                "query. Pass case_date (YYYY-MM-DD) to exclude versions dated after the case and "
                "rules not yet applicable on that date. Each result is the whole article the "
                "match is in (shortened around the match when very long, marked shortened), "
                "once per article; matched_paragraphs names the paragraphs that matched. "
                "Keyword search only, not legal advice. Reads local files and makes no model "
                "calls."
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
            name="list_my_decisions",
            description=(
                "List the alerts the signed-in analyst has made a decision on (escalate, "
                "dismiss or needs_more_info), newest first: each alert once, with their latest "
                "decision on it and whether it is still the alert's current decision; when it is "
                "not, replaced_by says who replaced it, with which decision and when. "
                "total_alerts counts all of them, even beyond limit. Reads saved decisions "
                "only; it does not show which alerts had a prosecution/defense review run."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LISTED_DECISIONS}
                },
                "additionalProperties": False,
            },
            execute=lambda arguments: _list_my_decisions(store, current_analyst, arguments),
        ),
        ChatTool(
            name="record_analyst_decision",
            description=(
                "Save the analyst's decision on an alert: escalate, dismiss, or needs_more_info, "
                "with an optional note. Call it only when the analyst explicitly states a decision; "
                "never decide for them. If the alert already has a decision, the result asks for "
                "confirmation: ask the analyst, then call again with confirm_change=true only if "
                "they agree. Earlier decisions are kept as history. The decision is saved "
                "under the signed-in analyst's name."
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
            execute=lambda arguments: _record_analyst_decision(
                store, current_analyst, arguments
            ),
        ),
    )
