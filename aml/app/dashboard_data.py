"""What the two dashboards count: analyst activity and the scored transactions.

Plain pandas, so the counting is tested on small frames (aml/app/tests). Only the cached
loader at the bottom touches files or Streamlit. Ground-truth columns are never read: the
transactions page shows what the model flagged, never whether a flag was right.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from alerts_data import REVIEW_STATUSES, RISK_LEVELS, SCORES_PATH, risk_level

from agents.decisions import AnalystDecision

# ------------------------------------------------------------------ analyst activity

# Stacking order of every decision chart. Red and green are hard to tell apart for
# red-green colour-blind readers, so violet always sits between them.
DECISION_ORDER = ("escalate", "needs_more_info", "dismiss")
# Activity words: a dismissed alert is Closed, as on the Alerts page.
DECISION_NAMES = {"escalate": "Escalated", "needs_more_info": "More info requested",
                  "dismiss": "Closed"}


@dataclass(frozen=True)
class Period:
    """A time window back from now, and the bar width of its over-time chart."""

    label: str
    length: pd.Timedelta
    bucket: str  # pandas frequency of one bar
    bucket_label: str  # how a bar is described: "Decisions per <bucket_label>"


PERIODS = (
    Period("Last hour", pd.Timedelta(hours=1), "5min", "5 minutes"),
    Period("Last 24 hours", pd.Timedelta(hours=24), "1h", "hour"),
    Period("Last 7 days", pd.Timedelta(days=7), "1D", "day"),
    Period("Last 30 days", pd.Timedelta(days=30), "1D", "day"),
)
DECISION_COLUMNS = ("row_id", "decision", "note", "recorded_at", "analyst")


def decisions_frame(history: Sequence[AnalystDecision]) -> pd.DataFrame:
    """The decision history as a table, oldest first, with recorded_at as UTC time.

    analyst is the name, or "Unknown analyst" for decisions saved before names were kept.
    """
    rows = [{**asdict(item), "analyst": item.analyst_label} for item in history]
    frame = pd.DataFrame(rows, columns=list(DECISION_COLUMNS))
    frame["recorded_at"] = pd.to_datetime(frame["recorded_at"], utc=True, format="ISO8601")
    frame["row_id"] = frame["row_id"].astype("int64")
    return frame.reset_index(drop=True)


def in_period(
    decisions: pd.DataFrame, period: Period, now: pd.Timestamp, analyst: str | None = None
) -> pd.DataFrame:
    """The decisions made in the period ending now, by one analyst or (None) by everyone."""
    start = now - period.length
    chosen = decisions[(decisions["recorded_at"] > start) & (decisions["recorded_at"] <= now)]
    if analyst is not None:
        chosen = chosen[chosen["analyst"] == analyst]
    return chosen


def activity_counts(decisions: pd.DataFrame) -> dict[str, float | int | None]:
    """How many decisions of each kind, the total, and the share escalated (None if none)."""
    counts: dict[str, float | int | None] = {
        decision: int((decisions["decision"] == decision).sum()) for decision in DECISION_ORDER
    }
    total = len(decisions)
    counts["total"] = total
    counts["escalation_rate"] = counts["escalate"] / total if total else None
    return counts


def decisions_over_time(
    decisions: pd.DataFrame, period: Period, now: pd.Timestamp
) -> pd.DataFrame:
    """Decisions per bar of the period: one row per bar and decision, zero where none.

    Every bar of the period is listed, so a quiet hour shows as a gap, not a missing bar.
    """
    starts = pd.date_range(
        (now - period.length).floor(period.bucket), now.floor(period.bucket), freq=period.bucket
    )
    counts = (
        decisions.assign(bucket=decisions["recorded_at"].dt.floor(period.bucket))
        .groupby(["bucket", "decision"])
        .size()
    )
    grid = pd.MultiIndex.from_product([starts, DECISION_ORDER], names=["bucket", "decision"])
    return counts.reindex(grid, fill_value=0).rename("decisions").reset_index()


def decisions_by(decisions: pd.DataFrame, column: str, order: Iterable[str]) -> pd.DataFrame:
    """Decisions per value of column (e.g. analyst, risk) and decision, zero where none."""
    grid = pd.MultiIndex.from_product([list(order), DECISION_ORDER], names=[column, "decision"])
    counts = decisions.groupby([column, "decision"]).size()
    return counts.reindex(grid, fill_value=0).rename("decisions").reset_index()


def decision_table(counts: pd.DataFrame, index: str, order: Iterable | None = None) -> pd.DataFrame:
    """A chart's counts as a table for reading: one row per index value, one column per
    kind of decision in chart order, named as on the chart."""
    table = counts.pivot(index=index, columns="decision", values="decisions")
    table = table[list(DECISION_ORDER)].rename(columns=DECISION_NAMES)
    table.columns.name = None
    return table.reindex(list(order)) if order is not None else table


def with_risk(decisions: pd.DataFrame, alerts: pd.DataFrame) -> pd.DataFrame:
    """Each decision with its alert's risk level (High, Medium, Low)."""
    return decisions.merge(alerts[["row_id", "risk"]], on="row_id", how="inner")


def changed_decisions(all_decisions: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """The chosen decisions that replaced a different earlier decision on the same alert.

    all_decisions is the whole history, oldest first: the earlier decision may be older
    than the period. Saving the same decision again is not a change.
    """
    previous = all_decisions.groupby("row_id")["decision"].shift(1)
    changed = previous.notna() & (previous != all_decisions["decision"])
    result = all_decisions.assign(previous=previous)[changed]
    return result[result.index.isin(chosen.index)]


def queue_counts(statuses: pd.Series) -> dict[str, int]:
    """How many alerts are in each review status now (Pending, In review, ...)."""
    counts = statuses.value_counts()
    return {status: int(counts.get(status, 0)) for status in REVIEW_STATUSES}


# ------------------------------------------------------------------ transactions

# Read from the committed scores and serving files. Never the label columns
# (y, Attempt ID, Pattern Type) nor the sampling columns (weight, seed_from, ...).
META_PATH = SCORES_PATH.parents[1] / "serving" / "test_meta.parquet"
SCORE_COLUMNS = ["row_id", "Timestamp", "score_lgbm_all", "alert_lgbm_all"]
META_COLUMNS = ["row_id", "Payment Format", "amount_usd"]

# One bar per power of ten of the USD amount: amounts span from cents to hundreds of millions.
AMOUNT_EDGES = (1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8)
AMOUNT_LABELS = ("Under $1", "$1–10", "$10–100", "$100–1K", "$1K–10K", "$10K–100K",
                 "$100K–1M", "$1M–10M", "$10M–100M", "$100M and over")


def transactions_frame(scores: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Every scored transaction: timestamp, payment_format, amount_usd, score, flagged, risk.

    risk is the alert's risk band, and empty for a transaction that was not flagged.
    """
    frame = scores[SCORE_COLUMNS].merge(meta[META_COLUMNS], on="row_id", how="left")
    frame = frame.rename(columns={
        "Timestamp": "timestamp",
        "score_lgbm_all": "score",
        "alert_lgbm_all": "flagged",
        "Payment Format": "payment_format",
    })
    frame["flagged"] = frame["flagged"].astype(bool)
    frame["risk"] = frame["score"].map(risk_level).where(frame["flagged"])
    return frame


def filter_transactions(
    transactions: pd.DataFrame, first_day, last_day, formats: Sequence[str] = ()
) -> pd.DataFrame:
    """The transactions from first_day to last_day (both whole days), in the chosen
    payment formats (all of them when none are chosen)."""
    day = transactions["timestamp"].dt.date
    chosen = transactions[(day >= first_day) & (day <= last_day)]
    if formats:
        chosen = chosen[chosen["payment_format"].isin(formats)]
    return chosen


def transaction_summary(transactions: pd.DataFrame) -> dict[str, float | int | None]:
    """Counts and USD volume of all and of flagged transactions, and the share flagged."""
    count = len(transactions)
    flagged = int(transactions["flagged"].sum())
    return {
        "transactions": count,
        "flagged": flagged,
        "flag_rate": flagged / count if count else None,
        "volume": float(transactions["amount_usd"].sum()),
        "flagged_volume": float(transactions.loc[transactions["flagged"], "amount_usd"].sum()),
    }


def per_hour(transactions: pd.DataFrame) -> pd.DataFrame:
    """Transactions and alerts in each hour, every hour from the first to the last listed."""
    if transactions.empty:
        return pd.DataFrame(columns=["hour", "transactions", "alerts"])
    hour = transactions["timestamp"].dt.floor("h")
    counts = transactions.groupby(hour).agg(
        transactions=("flagged", "size"), alerts=("flagged", "sum")
    )
    hours = pd.date_range(hour.min(), hour.max(), freq="h", name="timestamp")
    counts = counts.reindex(hours, fill_value=0).astype("int64")
    return counts.rename_axis("hour").reset_index()


def flag_rate_by_format(transactions: pd.DataFrame) -> pd.DataFrame:
    """Per payment format: transactions, alerts and the share flagged, highest share first."""
    table = transactions.groupby("payment_format", observed=True).agg(
        transactions=("flagged", "size"), alerts=("flagged", "sum")
    )
    table["flag_rate"] = table["alerts"] / table["transactions"]
    return table.sort_values("flag_rate", ascending=False).reset_index()


def risk_counts(transactions: pd.DataFrame) -> dict[str, int]:
    """How many of the flagged transactions are High, Medium and Low risk."""
    counts = transactions["risk"].value_counts()
    return {level: int(counts.get(level, 0)) for level in RISK_LEVELS}


def amount_distribution(transactions: pd.DataFrame) -> pd.DataFrame:
    """The share of flagged and of not-flagged transactions in each amount band.

    Shares, not counts: about 1 in 100 transactions is flagged, so counts would hide the
    flagged ones. Each group's shares add up to 1.
    """
    band = pd.Categorical.from_codes(
        np.searchsorted(AMOUNT_EDGES, transactions["amount_usd"].to_numpy(), side="right"),
        categories=list(AMOUNT_LABELS),
    )
    group = np.where(transactions["flagged"], "Flagged", "Not flagged")
    counts = pd.crosstab(band, group, dropna=False).reindex(
        index=list(AMOUNT_LABELS), columns=["Flagged", "Not flagged"], fill_value=0
    )
    shares = counts / counts.sum().replace(0, np.nan)
    long = shares.fillna(0.0).rename_axis(index="amount", columns="group").stack()
    return long.rename("share").reset_index().assign(
        transactions=counts.stack().to_numpy()
    )


def compact_usd(amount: float) -> str:
    """A dollar amount for a tile: $950, $12.9K, $4.2M, $41.7B."""
    for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(amount) >= size:
            return f"${amount / size:,.1f}{suffix}"
    return f"${amount:,.0f}"


@st.cache_data(show_spinner=False)
def _load_transactions(scores_path: str, meta_path: str, modified: float) -> pd.DataFrame:
    # `modified` is only part of the cache key, so new files are picked up.
    scores = pd.read_parquet(scores_path, columns=SCORE_COLUMNS)
    meta = pd.read_parquet(meta_path, columns=META_COLUMNS)
    return transactions_frame(scores, meta)


def load_transactions(
    scores_path: Path = SCORES_PATH, meta_path: Path = META_PATH
) -> pd.DataFrame:
    """Every transaction the model scored on the test days (8-10 Sep 2022), with its flag."""
    modified = max(scores_path.stat().st_mtime, meta_path.stat().st_mtime)
    return _load_transactions(str(scores_path), str(meta_path), modified)


def names_in(decisions: pd.DataFrame, analysts: Iterable[str]) -> list[str]:
    """The analysts to offer in the filter: the configured ones, then any other name in the
    history (such as "Unknown analyst"), in that order."""
    names = list(analysts)
    return names + sorted(set(decisions["analyst"]) - set(names))
