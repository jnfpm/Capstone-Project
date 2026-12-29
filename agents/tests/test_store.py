"""The local store and the decision rules, on the small example in conftest.py. Offline."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pandas as pd
import pytest
from conftest import ALICE, ANALYST, BOB, NOON, ROWS, alert

from agents import config
from agents.decisions import (
    MAX_NOTE_LENGTH,
    UNKNOWN_ANALYST,
    latest_decision,
    record_decision,
)
from agents.store import (
    OUTPUT_COLUMNS,
    STORE_ERRORS,
    MongoStore,
    ParquetStore,
    from_mongo,
    make_store,
    to_mongo,
)

WINDOW = (NOON - pd.Timedelta(hours=48), NOON)


def amounts(rows):
    return [row["Amount Paid"] for row in rows]


# ------------------------------------------------------------------ transactions


def test_the_alert_transaction_comes_with_the_source_columns_only(parquet_store):
    row = parquet_store.alert_transaction(1, alert())

    assert list(row) == list(OUTPUT_COLUMNS)  # no acct_from, no label: what agents may see
    assert row["Amount Paid"] == 500 and row["Account"] == "A" and row["Account.1"] == "B"


def test_two_transfers_at_the_same_time_are_told_apart_by_the_usd_amount(parquet_store):
    euro_transfer = parquet_store.alert_transaction(7, alert(amount_usd=300 / 0.85))

    assert euro_transfer["Payment Currency"] == "Euro"


def test_an_alert_that_matches_two_transfers_is_never_given_either(parquet_store):
    with pytest.raises(LookupError):
        parquet_store.alert_transaction(1, alert(amount_usd=None))


def test_an_alert_with_no_transfer_raises_lookup_error(parquet_store):
    with pytest.raises(LookupError):
        parquet_store.alert_transaction(1, {**alert(), "Timestamp": NOON + pd.Timedelta(days=1)})


def test_history_is_the_window_before_the_alert_newest_first(parquet_store):
    rows, truncated = parquet_store.history(ALICE, BOB, *WINDOW, limit=20)

    # 300 and 200 share a time: the sender's account orders them, 20:B before 40:D.
    # Not the alert itself (the end is excluded), not 999 (other accounts), not 50 (too old).
    assert amounts(rows) == [300, 200, 100]
    assert truncated is False


def test_a_long_history_is_cut_at_the_limit_and_says_so(parquet_store):
    rows, truncated = parquet_store.history(ALICE, BOB, *WINDOW, limit=2)

    assert amounts(rows) == [300, 200]
    assert truncated is True


def test_a_missing_data_file_is_an_error_the_tools_catch(tmp_path):
    store = ParquetStore(files=[tmp_path / "absent.parquet"])

    with pytest.raises(FileNotFoundError) as raised:
        store.history(ALICE, BOB, *WINDOW, limit=20)
    assert isinstance(raised.value, STORE_ERRORS)


def test_a_mongodb_document_never_holds_a_label_and_reads_back_as_the_source_row():
    source = {**ROWS[0], "Is Laundering": 1, "Pattern Type": "FAN-OUT", "weight": 3.0}

    document = to_mongo(source)

    assert not {"Is Laundering", "Pattern Type", "weight", "row_id"} & set(document)
    assert not any("." in field or " " in field for field in document)
    assert from_mongo(document) == {column: source[column] for column in OUTPUT_COLUMNS}


# ------------------------------------------------------------------ decisions


def test_no_decision_yet_is_none(parquet_store):
    assert latest_decision(1, parquet_store) is None


def test_a_changed_decision_is_appended_and_the_newest_is_current(parquet_store):
    record_decision(
        1, "needs_more_info", "  check the sender  ", parquet_store, analyst=ANALYST
    )
    record_decision(1, "escalate", "same pattern again", parquet_store, analyst=ANALYST)
    record_decision(2, "dismiss", "", parquet_store, analyst=ANALYST)

    current = latest_decision(1, parquet_store)
    assert (current.decision, current.note) == ("escalate", "same pattern again")
    with sqlite3.connect(parquet_store.decisions_path) as connection:
        kept = connection.execute("SELECT note FROM analyst_decisions WHERE row_id = 1").fetchall()
    assert kept == [("check the sender",), ("same pattern again",)]  # the audit trail stays


def test_the_alert_list_gets_each_alerts_newest_decision_in_one_read(parquet_store):
    assert parquet_store.current_decisions() == {}

    record_decision(1, "needs_more_info", "", parquet_store, analyst=ANALYST)
    record_decision(1, "escalate", "", parquet_store, analyst=ANALYST)
    record_decision(2, "dismiss", "", parquet_store, analyst=ANALYST)

    assert parquet_store.current_decisions() == {1: "escalate", 2: "dismiss"}


@pytest.mark.parametrize(
    ("row_id", "decision", "note"),
    [
        (1, "approve", ""),  # not a decision value
        (1, "dismiss", "x" * (MAX_NOTE_LENGTH + 1)),
        (True, "dismiss", ""),  # a bool is an int to Python, never a row_id
        ("1", "dismiss", ""),
    ],
)
def test_an_invalid_decision_is_refused_and_nothing_is_stored(
    parquet_store, row_id, decision, note
):
    with pytest.raises(ValueError):
        record_decision(row_id, decision, note, parquet_store, analyst=ANALYST)

    assert latest_decision(1, parquet_store) is None


def test_the_history_lists_every_decision_oldest_first_including_replaced_ones(parquet_store):
    assert parquet_store.decision_history() == []

    record_decision(1, "needs_more_info", "first", parquet_store, analyst=ANALYST)
    record_decision(2, "dismiss", "", parquet_store, analyst=ANALYST)
    record_decision(1, "escalate", "second", parquet_store, analyst=ANALYST)

    history = parquet_store.decision_history()
    assert [(d.row_id, d.decision, d.note) for d in history] == [
        (1, "needs_more_info", "first"),
        (2, "dismiss", ""),
        (1, "escalate", "second"),
    ]
    assert {d.analyst for d in history} == {ANALYST}


# ------------------------------------------------------------------ who decided


def test_each_decision_keeps_the_analyst_who_made_it(parquet_store):
    first, second = parquet_store.analyst_labels()
    record_decision(1, "needs_more_info", "", parquet_store, analyst=first)
    record_decision(1, "escalate", "", parquet_store, analyst=second)

    current = latest_decision(1, parquet_store)
    assert (current.analyst, current.analyst_label) == (second, second)
    with sqlite3.connect(parquet_store.decisions_path) as connection:
        kept = connection.execute("SELECT analyst FROM analyst_decisions ORDER BY id").fetchall()
    assert kept == [(first,), (second,)]  # the audit trail says who made each decision


@pytest.mark.parametrize("analyst", ["", "Someone Else", None])
def test_a_name_not_in_the_analyst_list_is_refused(parquet_store, analyst):
    with pytest.raises(ValueError, match="analyst"):
        record_decision(1, "dismiss", "", parquet_store, analyst=analyst)

    assert latest_decision(1, parquet_store) is None


def test_a_decisions_file_from_before_analysts_is_upgraded_and_keeps_its_decisions(
    parquet_store,
):
    # The table as it was before the analyst column, with one decision in it.
    with closing(sqlite3.connect(parquet_store.decisions_path)) as connection, connection:
        connection.execute(
            "CREATE TABLE analyst_decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "row_id INTEGER NOT NULL, decision TEXT NOT NULL, note TEXT NOT NULL, "
            "recorded_at TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO analyst_decisions (row_id, decision, note, recorded_at) "
            "VALUES (1, 'dismiss', 'old', '2026-12-01T09:00:00+00:00')"
        )

    old = latest_decision(1, parquet_store)
    assert (old.decision, old.note, old.analyst) == ("dismiss", "old", "")
    assert old.analyst_label == UNKNOWN_ANALYST

    record_decision(2, "escalate", "", parquet_store, analyst=ANALYST)  # new rows get a name
    assert latest_decision(2, parquet_store).analyst == ANALYST
    assert parquet_store.current_decisions() == {1: "dismiss", 2: "escalate"}
# ------------------------------------------------------------------ reviews


def review(row_id=1, outcome="supported"):
    """A small review document, as chat_tools.py builds one."""
    return {
        "row_id": row_id,
        "reviewed_at": "2026-12-21T16:00:00+00:00",
        "complete": True,
        "mediation": [{"prosecution_finding": 1, "outcome": outcome, "open_questions": []}],
    }


def test_an_alert_never_reviewed_has_no_review(parquet_store):
    assert parquet_store.latest_review(1) is None


def test_a_saved_review_reads_back_unchanged_and_the_newest_is_current(parquet_store):
    parquet_store.add_review(review(1, "supported"))
    parquet_store.add_review(review(1, "not_supported"))
    parquet_store.add_review(review(2))

    assert parquet_store.latest_review(1) == review(1, "not_supported")
    with sqlite3.connect(parquet_store.decisions_path) as connection:
        kept = connection.execute("SELECT COUNT(*) FROM reviews WHERE row_id = 1").fetchone()
    assert kept == (2,)  # the earlier review stays


@pytest.mark.parametrize("bad", [{"complete": True}, {"row_id": "1"}, {"row_id": True}])
def test_a_review_without_an_integer_row_id_is_refused(parquet_store, bad):
    with pytest.raises(TypeError):
        parquet_store.add_review(bad)


# ------------------------------------------------------------------ choosing the store


def test_without_mongodb_uri_the_app_uses_the_local_files():
    assert isinstance(make_store(), ParquetStore)  # conftest.py empties MONGODB_URI


def test_with_mongodb_uri_the_app_uses_mongodb(monkeypatch):
    # MongoClient connects on the first query, not here: no network is needed.
    monkeypatch.setattr(config, "MONGODB_URI", "mongodb://localhost:1")

    store = make_store()

    assert isinstance(store, MongoStore)
    store.client.close()


def test_mongo_decision_uses_directory_even_for_new_labels():
    # Exercise the MongoDB lookup without writing to Atlas.
    store = MongoStore("mongodb://localhost:1")
    try:
        store.users = Mock()
        store.users.distinct.return_value = ["Renamed", "Former", None, ""]
        store.add_decision = Mock()
        assert store.analyst_labels() == ("Former", "Renamed")
        store.users.distinct.assert_called_once_with("analyst_label")
        saved = record_decision(1, "dismiss", "", store, analyst="Renamed")
        assert saved.analyst == "Renamed"
        with pytest.raises(ValueError, match="analyst"):
            record_decision(1, "dismiss", "", store, analyst="Offline")
        store.add_decision.assert_called_once_with(saved)
    finally:
        store.client.close()
