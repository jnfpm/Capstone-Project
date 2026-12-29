"""What the tests share. No test reaches the network or the real data: the stores read the
small example below, in each test's own folder."""

import pandas as pd
import pytest

from agents import config
from agents.store import ParquetStore

config.MONGODB_URI = ""  # whatever .env says: the app's code under test uses the local store

ALICE, BOB, CAROL, DAVE = "10:A", "20:B", "30:C", "40:D"
NOON = pd.Timestamp("2022-09-05 12:00")


def transfer(row_id, when, sender, receiver, amount, currency="US Dollar", **extra):
    """One row as the subsample files hold it, plus the row_id MongoDB keeps."""
    from_bank, from_account = sender.split(":")
    to_bank, to_account = receiver.split(":")
    return {
        "row_id": row_id,
        "Timestamp": pd.Timestamp(when),
        "From Bank": int(from_bank),
        "Account": from_account,
        "To Bank": int(to_bank),
        "Account.1": to_account,
        "acct_from": sender,
        "acct_to": receiver,
        "Amount Paid": float(amount),
        "Amount Received": float(amount),
        "Payment Format": "ACH",
        "Payment Currency": currency,
        "Receiving Currency": currency,
        "Bank Name_from": f"Bank {from_bank}",
        "Bank Name_to": f"Bank {to_bank}",
        "Country_from": "PT",
        "Country_to": "ES",
        **extra,
    }


# The alert is row 1, Alice -> Bob at noon. The others test the history window and its order.
ROWS = [
    transfer(1, NOON, ALICE, BOB, 500),
    transfer(2, NOON - pd.Timedelta(hours=1), BOB, CAROL, 300),  # Bob sends: in
    transfer(3, NOON - pd.Timedelta(hours=1), DAVE, ALICE, 200),  # same time: order by sender
    transfer(4, NOON - pd.Timedelta(hours=3), CAROL, DAVE, 999),  # neither account: out
    transfer(5, NOON - pd.Timedelta(hours=48), ALICE, CAROL, 100),  # on the window's start: in
    transfer(6, NOON - pd.Timedelta(hours=49), ALICE, CAROL, 50),  # before the window: out
    transfer(7, NOON, ALICE, BOB, 300, currency="Euro"),  # same time and accounts as the alert
]
FX = {"US Dollar": 1.0, "Euro": 0.85}  # units per US dollar
ALERT = {"Timestamp": NOON, "acct_from": ALICE, "acct_to": BOB, "Payment Format": "ACH"}


def alert(amount_usd=500.0):
    """The alert as the model's files describe it: no source columns but the USD amount."""
    return {**ALERT, "amount_usd": amount_usd}


@pytest.fixture(autouse=True)
def keyword_search(monkeypatch):
    """Whatever .env says: the semantic model may not be installed."""
    monkeypatch.setattr(config, "REGULATION_SEARCH", "keyword")


@pytest.fixture
def parquet_store(tmp_path):
    """ParquetStore over the example rows, split in two files as the subsample is in three,
    with its own FX table and decisions file."""
    frame = pd.DataFrame(ROWS).drop(columns="row_id")  # the subsample files have no row_id
    files = [tmp_path / "train.parquet", tmp_path / "test.parquet"]
    frame.iloc[:4].to_parquet(files[0], index=False)
    frame.iloc[4:].to_parquet(files[1], index=False)
    fx_path = tmp_path / "fx_table.csv"
    pd.DataFrame({"currency": list(FX), "units_per_usd": list(FX.values())}).to_csv(
        fx_path, index=False
    )
    return ParquetStore(files=files, fx_path=fx_path, decisions_path=tmp_path / "decisions.db")
