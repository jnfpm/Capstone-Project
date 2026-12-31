"""Dashboard · Transactions: what the model scored and flagged on the test days.

The numbers are the model's test sample (8-10 Sep 2022, synthetic IBM AML data), counted as
they are, not weighted up to a whole bank's volume. "Flagged" means the model put the
transaction in its daily alert set: a reason to review, not proof of laundering.
"""

from __future__ import annotations

import dashboard_charts as charts
import dashboard_data as data
import streamlit as st
from alerts_data import RISK_LEVELS
from components import RISK_STYLES, summary_tiles
from styles import SECONDARY_TEXT, VIOLET

st.title("Transactions")
st.caption(
    "What the model scored and flagged. Counts from the model's test sample "
    "(8–10 Sep 2022, synthetic data), not a full bank's volume. A flag is a reason to "
    "review, not proof of wrongdoing."
)

transactions = data.load_transactions()
first_day = transactions["timestamp"].min().date()
last_day = transactions["timestamp"].max().date()
formats = sorted(transactions["payment_format"].dropna().unique())

# ------------------------------------------------------------------ filters (scope everything)

dates_column, formats_column, _ = st.columns([1.3, 2, 1], vertical_alignment="bottom")
with dates_column:
    dates = st.date_input(
        "Days",
        value=(first_day, last_day),
        min_value=first_day,
        max_value=last_day,
        format="DD/MM/YYYY",
        key="transactions_days",
    )
with formats_column:
    chosen_formats = st.multiselect(
        "Payment formats", formats, placeholder="All formats", key="transactions_formats"
    )
# While a range is being picked, the widget holds only its first day.
start, end = (dates[0], dates[-1]) if dates else (first_day, last_day)
chosen = data.filter_transactions(transactions, start, end, chosen_formats)

if chosen.empty:
    st.info("No transactions match these filters.")
    st.stop()

# ------------------------------------------------------------------ headline numbers

summary = data.transaction_summary(chosen)
summary_tiles([
    ("Transactions scored", summary["transactions"], "in the sample", SECONDARY_TEXT),
    ("Alerts flagged", summary["flagged"], "by the model", VIOLET),
    ("Flag rate", f"{summary['flag_rate']:.2%}", "of transactions", VIOLET),
    ("Volume", data.compact_usd(summary["volume"]), "all transactions, USD", SECONDARY_TEXT),
    ("Flagged volume", data.compact_usd(summary["flagged_volume"]), "USD", VIOLET),
])
risk = data.risk_counts(chosen)
st.markdown("**Flagged alerts by risk level**")
summary_tiles([
    (f"{level} risk", risk[level], f"score {band}", RISK_STYLES[level][0])
    for level, band in zip(RISK_LEVELS, ("0.70 and above", "0.30 to 0.70", "below 0.30"), strict=True)
])

# ------------------------------------------------------------------ over time

hours = data.per_hour(chosen)
with st.container(border=True):
    st.markdown("**Transactions and alerts per hour**")
    st.caption("Two charts on one time axis: their scales differ about a hundredfold.")
    st.altair_chart(
        charts.transactions_per_hour(hours),
        width="stretch",
        theme=None,
        alt="Line chart of transactions per hour.",
    )
    st.altair_chart(
        charts.alerts_per_hour(hours),
        width="stretch",
        theme=None,
        alt="Column chart of alerts flagged per hour.",
    )
    with st.expander("Show the data"):
        st.dataframe(
            hours.assign(flag_rate=lambda table: table["alerts"] / table["transactions"]),
            hide_index=True,
            column_config={
                "hour": st.column_config.DatetimeColumn("Hour", format="D MMM, HH:00"),
                "transactions": st.column_config.NumberColumn("Transactions", format="%d"),
                "alerts": st.column_config.NumberColumn("Alerts", format="%d"),
                "flag_rate": st.column_config.NumberColumn("Flag rate", format="percent"),
            },
        )

# ------------------------------------------------------------------ proportions

format_column, amount_column = st.columns(2, gap="medium")
with format_column, st.container(border=True):
    st.markdown("**Share flagged by payment format**")
    by_format = data.flag_rate_by_format(chosen)
    st.altair_chart(
        charts.flag_rate_by_format(by_format),
        width="stretch",
        theme=None,
        alt="Bar chart of the share of each payment format that was flagged, highest first.",
    )
    with st.expander("Show the data"):
        st.dataframe(
            by_format,
            hide_index=True,
            column_config={
                "payment_format": "Payment format",
                "transactions": st.column_config.NumberColumn("Transactions", format="%d"),
                "alerts": st.column_config.NumberColumn("Alerts", format="%d"),
                "flag_rate": st.column_config.NumberColumn("Share flagged", format="percent"),
            },
        )

with amount_column, st.container(border=True):
    st.markdown("**Amounts: flagged vs not flagged**")
    st.caption("Each group as a share of itself, so the few flagged ones stay visible.")
    amounts = data.amount_distribution(chosen)
    st.altair_chart(
        charts.amount_distribution(amounts, list(data.AMOUNT_LABELS)),
        width="stretch",
        theme=None,
        alt="Grouped columns comparing how flagged and other transactions spread over "
        "amount bands.",
    )
    with st.expander("Show the data"):
        st.dataframe(
            amounts.pivot(index="amount", columns="group", values="share")
            .reindex(list(data.AMOUNT_LABELS)),
            column_config={
                "Flagged": st.column_config.NumberColumn("Flagged", format="percent"),
                "Not flagged": st.column_config.NumberColumn("Not flagged", format="percent"),
            },
        )
