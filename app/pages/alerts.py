"""Alerts page: the flagged alerts as clickable cards, with filters and pages."""

from __future__ import annotations

import math

import streamlit as st
from alerts_data import REVIEW_STATUSES, RISK_LEVELS, load_alerts, load_statuses
from components import (
    RISK_STYLES,
    STATUS_STYLES,
    alert_card,
    inject_alert_card_css,
    summary_tiles,
)

from clear.store import STORE_ERRORS

PAGE_SIZES = (10, 20, 50, 100)
SORT_OPTIONS = {
    "Highest risk": (["score", "timestamp"], [False, True]),
    "Newest first": (["timestamp", "score"], [False, False]),
    "Oldest first": (["timestamp", "score"], [True, False]),
}

alerts = load_alerts()
try:
    statuses = load_statuses(st.session_state.store)  # the store is made in main.py
except STORE_ERRORS as error:
    # Say so: an unreadable decision list must not look like "no alert was decided".
    st.warning(f"Could not load analyst decisions, so every status shows as Pending: {error}")
    statuses = {}
alerts["status"] = alerts["row_id"].map(statuses).fillna("Pending")

first_day = alerts["timestamp"].min().date()
last_day = alerts["timestamp"].max().date()

# --- Filter state ---------------------------------------------------------------
# Widgets keep their values in st.session_state under these keys.
DEFAULT_FILTERS = {
    "filter_risk": [],
    "filter_status": [],
    "filter_dates": (first_day, last_day),
    "filter_account": "",
}
DEFAULT_VIEW = {**DEFAULT_FILTERS, "alerts_sort": "Highest risk", "alerts_page_size": PAGE_SIZES[0]}

# Streamlit forgets widget values when the analyst leaves the page, so restore the
# copies saved at the end of the last visit: filters survive a trip to a case.
for key, value in DEFAULT_VIEW.items():
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(f"saved_{key}", value)


def clear_filters() -> None:
    for key, value in DEFAULT_FILTERS.items():
        st.session_state[key] = value


def go_to_page(page: int) -> None:
    st.session_state.alerts_page = page


# Choosing every option of a filter hides no alert, so it does not count as a filter.
ALL_OPTIONS = {"filter_risk": set(RISK_LEVELS), "filter_status": set(REVIEW_STATUSES)}


def active_filter_count() -> int:
    return sum(
        st.session_state[key] != value
        and set(st.session_state[key]) != ALL_OPTIONS.get(key)
        for key, value in DEFAULT_FILTERS.items()
    )


# --- Header -----------------------------------------------------------------
st.title("Alerts")
st.caption("Transactions flagged by the model for review. Open an alert to see its case.")

total = len(alerts)
high = int((alerts["risk"] == "High").sum())
high_share = f"{high / total:.0%} of all alerts" if total else ""
open_count = int((alerts["status"] != "Closed").sum())
pending = int((alerts["status"] == "Pending").sum())
escalated = int((alerts["status"] == "Escalated").sum())
summary_tiles([
    ("Open alerts", open_count, f"of {total:,} flagged", STATUS_STYLES["In review"][0]),
    ("High risk", high, high_share, RISK_STYLES["High"][0]),
    ("Pending review", pending, "awaiting a decision", STATUS_STYLES["Pending"][0]),
    ("Escalated", escalated, "sent for investigation", STATUS_STYLES["Escalated"][0]),
])

# --- Toolbar: filters, sorting, page size --------------------------------------
with st.container(horizontal=True, vertical_alignment="bottom"):
    count = active_filter_count()
    with st.popover(
        f"Filters ({count})" if count else "Filters", icon=":material/filter_list:"
    ):
        st.pills("Risk level", RISK_LEVELS, selection_mode="multi", key="filter_risk")
        st.pills("Review status", REVIEW_STATUSES, selection_mode="multi", key="filter_status")
        st.date_input(
            "Date", min_value=first_day, max_value=last_day, format="DD/MM/YYYY",
            key="filter_dates",
        )
        st.text_input(
            "Account", placeholder="Search sender or receiver account", key="filter_account"
        )
        st.button("Clear filters", type="tertiary", on_click=clear_filters)

    st.space("stretch")
    sort_by = st.selectbox("Sort by", list(SORT_OPTIONS), key="alerts_sort", width=180)
    page_size = st.selectbox("Alerts per page", PAGE_SIZES, key="alerts_page_size", width=140)

# --- Apply filters and sorting -------------------------------------------------
shown = alerts
if st.session_state.filter_risk:
    shown = shown[shown["risk"].isin(st.session_state.filter_risk)]
if st.session_state.filter_status:
    shown = shown[shown["status"].isin(st.session_state.filter_status)]
dates = st.session_state.filter_dates
if len(dates) == 2:  # While a range is being picked, only the start date is set.
    days = shown["timestamp"].dt.date
    shown = shown[(days >= dates[0]) & (days <= dates[1])]
account = st.session_state.filter_account.strip()
if account:
    shown = shown[
        shown["acct_from"].str.contains(account, case=False, regex=False)
        | shown["acct_to"].str.contains(account, case=False, regex=False)
    ]
for key in DEFAULT_VIEW:
    st.session_state[f"saved_{key}"] = st.session_state[key]

columns, ascending = SORT_OPTIONS[sort_by]
shown = shown.sort_values(columns, ascending=ascending)

# Go back to the first page whenever the filters, sorting or page size change.
view = (
    tuple(st.session_state.filter_risk), tuple(st.session_state.filter_status),
    tuple(dates), account, sort_by, page_size,
)
if st.session_state.get("alerts_view") != view:
    st.session_state.alerts_view = view
    st.session_state.alerts_page = 1

page_count = max(1, math.ceil(len(shown) / page_size))
page = min(st.session_state.get("alerts_page", 1), page_count)
start = (page - 1) * page_size
page_alerts = shown.iloc[start : start + page_size]

# --- Alert cards ---------------------------------------------------------------
if shown.empty:
    st.info("No alerts match these filters.")
else:
    st.caption(f"Showing {start + 1:,}–{start + len(page_alerts):,} of {len(shown):,} alerts")
    inject_alert_card_css()
    with st.container(key="alert_list"):
        for _, alert in page_alerts.iterrows():
            if alert_card(alert):
                st.switch_page("pages/case.py", query_params={"alert": str(alert["row_id"])})

    # --- Pagination --------------------------------------------------------------
    with st.container(horizontal=True, horizontal_alignment="center", vertical_alignment="center"):
        st.button(
            "Previous", icon=":material/chevron_left:", disabled=page <= 1,
            on_click=go_to_page, args=(page - 1,),
        )
        st.markdown(f"Page **{page}** of **{page_count}**", width="content")
        st.button(
            "Next", icon=":material/chevron_right:", disabled=page >= page_count,
            on_click=go_to_page, args=(page + 1,),
        )
