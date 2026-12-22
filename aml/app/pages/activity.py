"""Dashboard · Analyst activity: what analysts decided in a period, and the queue now.

Counts every decision saved in the period, including ones that replaced an earlier decision;
the queue counts each alert once, by its current decision.
"""

from __future__ import annotations

import dashboard_charts as charts
import dashboard_data as data
import pandas as pd
import streamlit as st
from alerts_data import RISK_LEVELS, load_alerts, load_statuses
from components import STATUS_STYLES, summary_tiles
from styles import VIOLET

from agents import config
from agents.store import STORE_ERRORS

ALL_ANALYSTS = "All analysts"
TABLE_ROWS = 50  # the most recent decisions listed under the charts

store = st.session_state.store  # made once per tab in main.py

st.title("Analyst activity")
st.caption("What analysts decided about alerts, and where the alert queue stands. Times in UTC.")

try:
    decisions = data.decisions_frame(store.decision_history())
    statuses = load_statuses(store)
except STORE_ERRORS as error:
    # Say so: an unreadable history must not look like "nobody decided anything".
    st.error(f"Could not load analyst decisions, so there is no activity to show: {error}")
    st.stop()
alerts = load_alerts()
now = pd.Timestamp.now(tz="UTC")

# ------------------------------------------------------------------ filters (scope everything)

period_column, analyst_column, _ = st.columns([2.2, 1.2, 1], vertical_alignment="bottom")
with period_column:
    period_label = st.segmented_control(
        "Period",
        [period.label for period in data.PERIODS],
        default="Last 24 hours",
        required=True,
        key="activity_period",
    )
with analyst_column:
    analyst_choice = st.selectbox(
        "Analyst",
        [ALL_ANALYSTS, *data.names_in(decisions, config.ANALYSTS)],
        key="activity_analyst",
    )
period = next(item for item in data.PERIODS if item.label == period_label)
analyst = None if analyst_choice == ALL_ANALYSTS else analyst_choice
who = "the team" if analyst is None else analyst
chosen = data.in_period(decisions, period, now, analyst)
counts = data.activity_counts(chosen)

# ------------------------------------------------------------------ decisions in the period

rate = counts["escalation_rate"]
summary_tiles([
    ("Decisions", counts["total"], f"by {who}, {period.label.lower()}", VIOLET),
    ("Escalated", counts["escalate"], "sent for investigation", STATUS_STYLES["Escalated"][0]),
    ("More info requested", counts["needs_more_info"], "kept in review",
     STATUS_STYLES["In review"][0]),
    ("Closed", counts["dismiss"], "dismissed", STATUS_STYLES["Closed"][0]),
    ("Escalation rate", f"{rate:.0%}" if rate is not None else "—", "of these decisions",
     STATUS_STYLES["Escalated"][0]),
])

if chosen.empty:
    st.info(f"No decisions by {who} in the {period.label.lower()}.")
else:
    with st.container(border=True):
        st.markdown(f"**Decisions per {period.bucket_label}**")
        over_time = data.decisions_over_time(chosen, period, now)
        st.altair_chart(
            charts.decisions_over_time(over_time, period),
            width="stretch",
            theme=None,
            alt=f"Stacked columns of decisions per {period.bucket_label}, by kind.",
        )
        with st.expander("Show the data"):
            st.dataframe(
                data.decision_table(over_time, "bucket").loc[lambda table: table.sum(axis=1) > 0],
                column_config={"bucket": st.column_config.DatetimeColumn("From (UTC)")},
            )

    by_analyst_column, by_risk_column = st.columns(2, gap="medium")
    if analyst is None:
        with by_analyst_column, st.container(border=True):
            st.markdown("**Decisions by analyst**")
            names = data.names_in(chosen, config.ANALYSTS)
            by_analyst = data.decisions_by(chosen, "analyst", names)
            st.altair_chart(
                charts.decisions_by(by_analyst, "analyst", names),
                width="stretch",
                theme=None,
                alt="Horizontal stacked bars of each analyst's decisions, by kind.",
            )
            with st.expander("Show the data"):
                st.dataframe(data.decision_table(by_analyst, "analyst", names))
    risk_column = by_risk_column if analyst is None else by_analyst_column
    with risk_column, st.container(border=True):
        st.markdown("**Decisions by alert risk**")
        st.caption("Are high-risk alerts escalated more often?")
        by_risk = data.decisions_by(data.with_risk(chosen, alerts), "risk", list(RISK_LEVELS))
        st.altair_chart(
            charts.decisions_by(by_risk, "risk", list(RISK_LEVELS)),
            width="stretch",
            theme=None,
            alt="Horizontal stacked bars of decisions on High, Medium and Low risk alerts.",
        )
        with st.expander("Show the data"):
            st.dataframe(data.decision_table(by_risk, "risk", RISK_LEVELS))

    changed = data.changed_decisions(decisions, chosen)
    with st.container(border=True):
        st.markdown(f"**Changed decisions · {len(changed):,}**")
        st.caption(
            "Decisions that replaced a different earlier decision on the same alert. "
            "The earlier one stays in the history."
        )
        if changed.empty:
            st.write("None in this period.")
        else:
            st.dataframe(
                changed.sort_values("recorded_at", ascending=False).assign(
                    previous=lambda table: table["previous"].map(data.DECISION_NAMES),
                    decision=lambda table: table["decision"].map(data.DECISION_NAMES),
                )[["recorded_at", "row_id", "analyst", "previous", "decision"]],
                hide_index=True,
                column_config={
                    "recorded_at": st.column_config.DatetimeColumn("Changed (UTC)"),
                    "row_id": st.column_config.NumberColumn("Alert", format="%d"),
                    "analyst": "Analyst",
                    "previous": "From",
                    "decision": "To",
                },
            )

    with st.container(border=True):
        st.markdown("**Recent decisions**")
        st.caption("Select a row to open the alert's case.")
        recent = (
            chosen.sort_values("recorded_at", ascending=False)
            .head(TABLE_ROWS)
            .assign(decision=lambda table: table["decision"].map(data.DECISION_NAMES))
            [["recorded_at", "row_id", "analyst", "decision", "note"]]
            .reset_index(drop=True)
        )
        picked = st.dataframe(
            recent,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="activity_recent",
            column_config={
                "recorded_at": st.column_config.DatetimeColumn("Time (UTC)"),
                "row_id": st.column_config.NumberColumn("Alert", format="%d"),
                "analyst": "Analyst",
                "decision": "Decision",
                "note": st.column_config.TextColumn("Note", width="large"),
            },
        )
        rows = picked.selection.rows if picked else []
        if rows:
            st.switch_page(
                "pages/case.py", query_params={"alert": str(recent.loc[rows[0], "row_id"])}
            )

# ------------------------------------------------------------------ the queue now

st.subheader("Alert queue now")
st.caption("Every flagged alert by its current decision, for the whole team.")
queue = data.queue_counts(alerts["row_id"].map(statuses).fillna("Pending"))
total = len(alerts)
reviewed = total - queue["Pending"]
summary_tiles([
    ("Pending", queue["Pending"], "no decision yet", STATUS_STYLES["Pending"][0]),
    ("In review", queue["In review"], "more info requested", STATUS_STYLES["In review"][0]),
    ("Escalated", queue["Escalated"], "sent for investigation", STATUS_STYLES["Escalated"][0]),
    ("Closed", queue["Closed"], "dismissed", STATUS_STYLES["Closed"][0]),
    ("Reviewed", f"{reviewed / total:.1%}" if total else "—", f"of {total:,} alerts", VIOLET),
])
