"""The source transactions of one alert, as the agents may see them: the alert's own transfer,
the 48 hours before it and, when an agent asks, the five days before those. Where the
transactions are kept is agents/store.py's concern; this module decides what is shown.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from agents.case_context import TRANSACTION_FIELDS
from agents.store import OUTPUT_COLUMNS, Store

HISTORY_WINDOW = pd.Timedelta(hours=48)  # the AML pipeline's own look-back
OLDER_WINDOW = pd.Timedelta(days=7)  # how far back get_extended_history reaches
MAX_HISTORY_ROWS = 20  # bounds the prompt, keeping the most recent transfers
# The transactions are the model's subsample: an account outside its seed accounts may have
# transfers that were never sampled. Every coverage note says so.
SOURCE_NOTE = "Source: account-based subsample; history complete for seed accounts only"

__all__ = ["OUTPUT_COLUMNS", "CaseDataResult", "load_case_data", "load_older_history"]


@dataclass(frozen=True)
class CaseDataResult:
    """The alert's transfer and its recent history, with what the lookup did and did not cover."""

    transactions: tuple[Mapping[str, object], ...]
    coverage_note: str


def _stable_source_id(row: Mapping[str, object]) -> str:
    """The same transfer always gets the same ID, from its approved fields only."""
    facts = {key: str(row.get(key, "")) for key in OUTPUT_COLUMNS}
    encoded = json.dumps(facts, sort_keys=True, separators=(",", ":"))
    return "txn-" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


def _prepare_record(row: Mapping[str, object]) -> dict[str, object]:
    """A source row with the field names of the case context, and nothing outside its allowlist."""
    record = {key: row.get(key) for key in OUTPUT_COLUMNS}
    record["acct_from"] = f"{row['From Bank']}:{row['Account']}"
    record["acct_to"] = f"{row['To Bank']}:{row['Account.1']}"
    record["country_from"] = row.get("Country_from")
    record["country_to"] = row.get("Country_to")
    record["transaction_id"] = _stable_source_id(row)
    return {
        key: value
        for key, value in record.items()
        if key in TRANSACTION_FIELDS or key == "transaction_id"
    }


def load_case_data(
    row_id: int,
    alert: Mapping[str, object],
    store: Store,
    *,
    max_history_rows: int = MAX_HISTORY_ROWS,
) -> CaseDataResult:
    """The alert's transfer first, then up to max_history_rows transfers of either account in
    the 48 hours before it, newest first."""
    if max_history_rows < 1:
        raise ValueError("max_history_rows must be at least 1.")
    timestamp = pd.Timestamp(alert["Timestamp"])
    target = store.alert_transaction(row_id, alert)
    history, truncated = store.history(
        str(alert["acct_from"]),
        str(alert["acct_to"]),
        timestamp - HISTORY_WINDOW,
        timestamp,  # excluded: the alert itself is the first record
        max_history_rows,
    )
    records = [_prepare_record(target), *(_prepare_record(row) for row in history)]
    coverage = (
        f"{SOURCE_NOTE}; target row_id={row_id}; "
        "prior-history window: 48 hours before the alert timestamp; "
        f"returned {len(history)} prior transfers involving either alert account; "
        f"history truncated: {'yes' if truncated else 'no'}."
    )
    return CaseDataResult(transactions=tuple(records), coverage_note=coverage)


def load_older_history(store: Store, alert_id: str, sender: str, receiver: str, timestamp):
    """Only the five extra days, as evidence. The agent cannot change the accounts or dates."""
    from agents.case_context import build_case_context

    start = timestamp - OLDER_WINDOW
    end = timestamp - HISTORY_WINDOW
    rows, truncated = store.history(sender, receiver, start, end, MAX_HISTORY_ROWS)
    # A short dataset may not cover the whole window. Never imply complete coverage.
    note = {
        "id": f"history-{alert_id}-older-coverage",
        "source": "case_record",
        "reference": f"Older history lookup for alert {alert_id}",
        "description": (
            f"{SOURCE_NOTE}. Available records from {start} inclusive to {end} exclusive for "
            f"either alert account: {len(rows)} returned. Limit reached with omitted rows: "
            f"{truncated}. Source coverage may be incomplete."
        ),
    }
    records = [_prepare_record(row) for row in rows]
    return build_case_context(alert_id, {}, records, {}, [note]).evidence
