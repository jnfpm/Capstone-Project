"""Load alerts and their review status for the app.

Only safe columns are read. Ground-truth columns (y, Attempt ID, Pattern Type) and
fields derived from them (explained, scheme_truncated) must never reach the app.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from clear.store import Store

SCORES_PATH = Path(__file__).resolve().parents[1] / "modelling" / "models" / "test_scores.parquet"
SAFE_COLUMNS = ["row_id", "Timestamp", "acct_from", "acct_to", "score_lgbm_all", "alert_lgbm_all"]

# Risk bands over the model score. Alerts are already flagged, so "Low" is still an alert.
HIGH_RISK = 0.7
MEDIUM_RISK = 0.3
RISK_LEVELS = ("High", "Medium", "Low")

REVIEW_STATUSES = ("Pending", "In review", "Escalated", "Closed")
# The analyst's latest decision (clear/decisions.py) sets the review status.
# An alert with no decision is Pending.
STATUS_BY_DECISION = {
    "needs_more_info": "In review",
    "escalate": "Escalated",
    "dismiss": "Closed",
}


def risk_level(score: float) -> str:
    """The risk band of a model score: High, Medium or Low."""
    if score >= HIGH_RISK:
        return "High"
    if score >= MEDIUM_RISK:
        return "Medium"
    return "Low"


@st.cache_data(show_spinner=False)
def _load_alerts(path: str, modified: float) -> pd.DataFrame:
    # `modified` is only part of the cache key, so a new scores file is picked up.
    scores = pd.read_parquet(path, columns=SAFE_COLUMNS)
    alerts = scores.loc[scores["alert_lgbm_all"].astype(bool)].drop(columns="alert_lgbm_all")
    alerts = alerts.rename(columns={"Timestamp": "timestamp", "score_lgbm_all": "score"})
    alerts["risk"] = alerts["score"].map(risk_level)
    return alerts.reset_index(drop=True)


def load_alerts() -> pd.DataFrame:
    """Return the flagged alerts: row_id, timestamp, acct_from, acct_to, score, risk."""
    return _load_alerts(str(SCORES_PATH), SCORES_PATH.stat().st_mtime)


def load_statuses(store: Store) -> dict[int, str]:
    """Return the review status of every alert that has a decision, by row_id.

    The decisions come from the store: MongoDB Atlas in the published app, local files
    otherwise. A failure to read them raises one of store.STORE_ERRORS.
    """
    return {
        row_id: STATUS_BY_DECISION[decision]
        for row_id, decision in store.current_decisions().items()
        if decision in STATUS_BY_DECISION
    }
