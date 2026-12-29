"""The dashboards' counting, on small hand-made frames. Offline, no Streamlit page runs.

No conftest.py here: agents/tests imports its own conftest by name, and a second one would
shadow it.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]  # aml/app: the pages import its modules by name
ROOT = APP.parents[1]
for path in (str(APP), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import dashboard_data as data

from agents.decisions import UNKNOWN_ANALYST, AnalystDecision

NOW = pd.Timestamp("2026-12-22 12:00", tz="UTC")
LAST_HOUR, LAST_DAY, LAST_WEEK, LAST_MONTH = data.PERIODS


def decision(row_id, kind, minutes_ago, analyst="Maiara"):
    when = (NOW - pd.Timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")
    return AnalystDecision(row_id, kind, "", when, analyst)


# Oldest first, as the store returns them.
HISTORY = [
    decision(1, "dismiss", 3 * 24 * 60),  # 3 days ago
    decision(2, "escalate", 23 * 60, "Joana"),  # 23 hours ago
    decision(1, "escalate", 50),  # changes alert 1, made 3 days ago
    decision(3, "needs_more_info", 30, ""),  # saved before names were kept
    decision(3, "needs_more_info", 10),  # the same decision again: not a change
    decision(4, "dismiss", 5, "Joana"),
]


@pytest.fixture
def decisions():
    return data.decisions_frame(HISTORY)


# ------------------------------------------------------------------ analyst activity


def test_the_history_becomes_a_table_in_utc_with_named_analysts(decisions):
    assert list(decisions.columns) == list(data.DECISION_COLUMNS)
    assert str(decisions["recorded_at"].dt.tz) == "UTC"
    assert decisions.loc[3, "analyst"] == UNKNOWN_ANALYST


def test_an_empty_history_is_an_empty_table_that_still_filters():
    empty = data.decisions_frame([])
    assert data.activity_counts(data.in_period(empty, LAST_DAY, NOW))["total"] == 0


@pytest.mark.parametrize(
    ("period", "expected"),
    [(LAST_HOUR, 4), (LAST_DAY, 5), (LAST_WEEK, 6), (LAST_MONTH, 6)],
)
def test_each_period_counts_the_decisions_made_in_it(decisions, period, expected):
    assert len(data.in_period(decisions, period, NOW)) == expected


def test_the_analyst_filter_keeps_only_their_decisions(decisions):
    joana = data.in_period(decisions, LAST_DAY, NOW, analyst="Joana")
    assert sorted(joana["row_id"]) == [2, 4]


def test_activity_counts_each_kind_and_the_share_escalated(decisions):
    counts = data.activity_counts(data.in_period(decisions, LAST_HOUR, NOW))

    assert (counts["escalate"], counts["needs_more_info"], counts["dismiss"]) == (1, 2, 1)
    assert counts["total"] == 4
    assert counts["escalation_rate"] == pytest.approx(0.25)


def test_no_decisions_means_no_escalation_rate_rather_than_zero(decisions):
    nobody = data.in_period(decisions, LAST_HOUR, NOW, analyst="Daniyal")
    assert data.activity_counts(nobody)["escalation_rate"] is None


def test_over_time_lists_every_bar_and_kind_with_zeros_where_quiet(decisions):
    chosen = data.in_period(decisions, LAST_HOUR, NOW)
    bars = data.decisions_over_time(chosen, LAST_HOUR, NOW)

    assert bars["bucket"].nunique() == 13  # 11:00, 11:05, ... 12:00
    assert len(bars) == 13 * 3
    assert bars["decisions"].sum() == 4
    at = bars.set_index(["bucket", "decision"])["decisions"]
    assert at[(pd.Timestamp("2026-12-22 11:10", tz="UTC"), "escalate")] == 1


def test_decisions_by_risk_includes_levels_with_no_decisions(decisions):
    alerts = pd.DataFrame({"row_id": [1, 2, 3, 4], "risk": ["High", "High", "Low", "Low"]})
    chosen = data.with_risk(data.in_period(decisions, LAST_DAY, NOW), alerts)

    table = data.decisions_by(chosen, "risk", ["High", "Medium", "Low"])

    assert len(table) == 3 * 3
    by = table.set_index(["risk", "decision"])["decisions"]
    assert (by[("High", "escalate")], by[("Medium", "dismiss")]) == (2, 0)
    assert (by[("Low", "needs_more_info")], by[("Low", "dismiss")]) == (2, 1)


def test_the_table_view_has_chart_order_and_chart_names(decisions):
    alerts = pd.DataFrame({"row_id": [1, 2, 3, 4], "risk": ["High", "High", "Low", "Low"]})
    chosen = data.with_risk(data.in_period(decisions, LAST_DAY, NOW), alerts)
    counts = data.decisions_by(chosen, "risk", ["High", "Medium", "Low"])

    table = data.decision_table(counts, "risk", ["High", "Medium", "Low"])

    assert list(table.columns) == ["Escalated", "More info requested", "Closed"]
    assert list(table.index) == ["High", "Medium", "Low"]
    assert table.loc["High", "Escalated"] == 2


def test_a_change_counts_when_it_replaces_an_older_different_decision(decisions):
    changed = data.changed_decisions(decisions, data.in_period(decisions, LAST_DAY, NOW))

    # Alert 1 went dismiss -> escalate (the dismiss was 3 days ago, outside the period).
    # Alert 3 was saved twice as needs_more_info: no change.
    assert list(changed["row_id"]) == [1]
    assert (changed.iloc[0]["previous"], changed.iloc[0]["decision"]) == ("dismiss", "escalate")


def test_the_queue_counts_every_status_even_when_empty():
    statuses = pd.Series(["Pending", "Pending", "Escalated"])
    assert data.queue_counts(statuses) == {
        "Pending": 2, "In review": 0, "Escalated": 1, "Closed": 0
    }


def test_the_analyst_filter_offers_the_team_then_other_names(decisions):
    assert data.names_in(decisions, ["Maiara", "Joana", "Daniyal"]) == [
        "Maiara", "Joana", "Daniyal", UNKNOWN_ANALYST
    ]


# ------------------------------------------------------------------ transactions


@pytest.fixture
def transactions():
    scores = pd.DataFrame({
        "row_id": [1, 2, 3, 4, 5],
        "Timestamp": pd.to_datetime([
            "2022-09-08 10:15", "2022-09-08 10:40", "2022-09-08 13:05",
            "2022-09-09 09:00", "2022-09-10 23:59",
        ]),
        "score_lgbm_all": [0.9, 0.0001, 0.4, 0.0002, 0.1],
        "alert_lgbm_all": [True, False, True, False, True],
        "y": [1, 0, 0, 0, 1],  # a label column: must never be read
    })
    meta = pd.DataFrame({
        "row_id": [1, 2, 3, 4, 5],
        "Payment Format": ["Wire", "ACH", "ACH", "Cheque", "Wire"],
        "amount_usd": [0.5, 50.0, 5_000.0, 50.0, 2e8],
        "weight": [1.0, 14.0, 14.0, 14.0, 1.0],  # a sampling column: must never be read
    })
    return data.transactions_frame(scores, meta)


def test_transactions_keep_no_label_or_sampling_column(transactions):
    assert set(transactions.columns) == {
        "row_id", "timestamp", "score", "flagged", "payment_format", "amount_usd", "risk"
    }


def test_only_flagged_transactions_get_a_risk_level(transactions):
    assert list(transactions["risk"].fillna("-")) == ["High", "-", "Medium", "-", "Low"]


def test_filtering_keeps_whole_days_and_chosen_formats(transactions):
    days = data.filter_transactions(transactions, date(2022, 9, 8), date(2022, 9, 9))
    assert list(days["row_id"]) == [1, 2, 3, 4]

    wires = data.filter_transactions(
        transactions, date(2022, 9, 8), date(2022, 9, 10), formats=["Wire"]
    )
    assert list(wires["row_id"]) == [1, 5]


def test_the_summary_counts_volume_and_share_flagged(transactions):
    summary = data.transaction_summary(transactions)

    assert (summary["transactions"], summary["flagged"]) == (5, 3)
    assert summary["flag_rate"] == pytest.approx(0.6)
    assert summary["flagged_volume"] == pytest.approx(0.5 + 5_000 + 2e8)


def test_the_summary_of_nothing_has_no_flag_rate(transactions):
    assert data.transaction_summary(transactions.iloc[0:0])["flag_rate"] is None


def test_per_hour_lists_every_hour_with_zeros_where_quiet(transactions):
    day = data.filter_transactions(transactions, date(2022, 9, 8), date(2022, 9, 8))
    hours = data.per_hour(day)

    assert list(hours["hour"].dt.hour) == [10, 11, 12, 13]
    assert list(hours["transactions"]) == [2, 0, 0, 1]
    assert list(hours["alerts"]) == [1, 0, 0, 1]


def test_flag_rate_by_format_is_ranked_highest_first(transactions):
    table = data.flag_rate_by_format(transactions)

    assert list(table["payment_format"]) == ["Wire", "ACH", "Cheque"]
    assert list(table["flag_rate"]) == pytest.approx([1.0, 0.5, 0.0])


def test_risk_counts_cover_every_level(transactions):
    assert data.risk_counts(transactions) == {"High": 1, "Medium": 1, "Low": 1}


@pytest.mark.parametrize(
    ("amount", "text"),
    [(0, "$0"), (950.4, "$950"), (12_900, "$12.9K"), (4.2e6, "$4.2M"), (41.7e9, "$41.7B")],
)
def test_amounts_are_shortened_for_tiles(amount, text):
    assert data.compact_usd(amount) == text


def test_amount_shares_add_up_to_one_per_group(transactions):
    shares = data.amount_distribution(transactions)

    assert len(shares) == len(data.AMOUNT_LABELS) * 2
    totals = shares.groupby("group")["share"].sum()
    assert totals["Flagged"] == pytest.approx(1.0)
    assert totals["Not flagged"] == pytest.approx(1.0)
    at = shares.set_index(["amount", "group"])
    assert at.loc[("Under $1", "Flagged"), "transactions"] == 1  # $0.50
    assert at.loc[("$100M and over", "Flagged"), "transactions"] == 1  # $200M
    assert at.loc[("$10–100", "Not flagged"), "share"] == pytest.approx(1.0)  # both $50
