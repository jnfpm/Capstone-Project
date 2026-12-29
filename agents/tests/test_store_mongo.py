"""Opt-in integration tests. Only run against a disposable clear_test database."""

import os

import pandas as pd
import pytest
from conftest import ALICE, ANALYST, BOB, NOON, ROWS, alert
from test_store import review

from agents.decisions import UNKNOWN_ANALYST, latest_decision, record_decision
from agents.store import MongoStore, to_mongo

# Only opt in with a disposable test instance. The shared URI may also reach clear_test.
URI = os.getenv("MONGODB_URI", "") if os.getenv("RUN_MONGO_TESTS") == "1" else ""
DATABASE = "clear_test"
COLLECTIONS = ("transactions", "analyst_decisions", "reviews", "counters")
pytestmark = pytest.mark.skipif(not URI, reason="Requires RUN_MONGO_TESTS=1 and MONGODB_URI")

WINDOW = (NOON - pd.Timedelta(hours=48), NOON)


def clear(store):
    for name in COLLECTIONS:  # Atlas's read-write role drops collections, not databases
        store.client[DATABASE].drop_collection(name)


@pytest.fixture
def mongo():
    store = MongoStore(URI, DATABASE)
    clear(store)  # what an earlier run left
    store.transactions.insert_many(
        [{"row_id": row["row_id"], **to_mongo(row)} for row in ROWS]  # as load_transactions.py
    )
    user_id = store.users.insert_one({"analyst_label": ANALYST}).inserted_id
    try:
        yield store
    finally:
        store.users.delete_one({"_id": user_id})
        clear(store)
        store.client.close()


def test_the_alert_transaction_is_found_by_row_id(mongo, parquet_store):
    assert mongo.alert_transaction(1, alert()) == parquet_store.alert_transaction(1, alert())


def test_a_row_id_that_points_at_another_transfer_is_refused(mongo):
    with pytest.raises(LookupError):
        mongo.alert_transaction(2, alert())  # row 2 is Bob -> Carol, not this alert


def test_an_unknown_row_id_raises_lookup_error(mongo):
    with pytest.raises(LookupError):
        mongo.alert_transaction(999, alert())


@pytest.mark.parametrize("limit", [20, 2])
def test_history_is_the_same_as_the_local_store_gives(mongo, parquet_store, limit):
    mongo_rows, mongo_truncated = mongo.history(ALICE, BOB, *WINDOW, limit=limit)
    local_rows, local_truncated = parquet_store.history(ALICE, BOB, *WINDOW, limit=limit)

    assert mongo_rows == local_rows  # same rows, same order, same column names and types
    assert mongo_truncated == local_truncated


def test_a_changed_decision_is_appended_and_the_newest_is_current(mongo):
    assert latest_decision(1, mongo) is None

    record_decision(1, "needs_more_info", "check the sender", mongo, analyst=ANALYST)
    # within the same second
    record_decision(1, "escalate", "same pattern again", mongo, analyst=ANALYST)

    assert latest_decision(1, mongo).decision == "escalate"
    assert mongo.decisions.count_documents({"row_id": 1}) == 2  # the audit trail stays


def test_the_history_is_the_same_as_the_local_store_gives(mongo, parquet_store):
    for store in (mongo, parquet_store):
        record_decision(1, "needs_more_info", "first", store, analyst=ANALYST)
        record_decision(2, "dismiss", "", store, analyst=ANALYST)
        record_decision(1, "escalate", "second", store, analyst=ANALYST)

    def key(decision):  # the times differ by the moment each store saved
        return (decision.row_id, decision.decision, decision.note, decision.analyst)

    assert [key(d) for d in mongo.decision_history()] == [
        key(d) for d in parquet_store.decision_history()
    ]


def test_a_decision_is_stored_with_its_analyst(mongo):
    record_decision(1, "escalate", "", mongo, analyst=ANALYST)

    assert latest_decision(1, mongo).analyst == ANALYST
    assert mongo.decisions.find_one({"row_id": 1})["analyst"] == ANALYST


def test_a_decision_saved_before_analysts_reads_as_unknown(mongo):
    # As the published app saved decisions before the analyst field existed.
    mongo.decisions.insert_one(
        {"seq": 1, "row_id": 1, "decision": "dismiss", "note": "old",
         "recorded_at": "2026-12-01T09:00:00+00:00"}
    )

    old = latest_decision(1, mongo)
    assert (old.decision, old.analyst, old.analyst_label) == ("dismiss", "", UNKNOWN_ANALYST)


def test_the_alert_list_gets_each_alerts_newest_decision_in_one_read(mongo):
    assert mongo.current_decisions() == {}

    record_decision(1, "needs_more_info", "", mongo, analyst=ANALYST)
    record_decision(1, "escalate", "", mongo, analyst=ANALYST)
    record_decision(2, "dismiss", "", mongo, analyst=ANALYST)

    assert mongo.current_decisions() == {1: "escalate", 2: "dismiss"}


def test_a_saved_review_reads_back_unchanged_and_the_newest_is_current(mongo, parquet_store):
    assert mongo.latest_review(1) is None

    for store in (mongo, parquet_store):
        store.add_review(review(1, "supported"))
        store.add_review(review(1, "not_supported"))

    assert mongo.latest_review(1) == review(1, "not_supported")
    assert mongo.latest_review(1) == parquet_store.latest_review(1)  # both stores agree
    assert mongo.reviews.count_documents({"row_id": 1}) == 2  # the earlier review stays
