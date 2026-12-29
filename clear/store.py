"""Transactions, analyst decisions and completed reviews: the only code that reads or writes
where they are kept, local files or MongoDB Atlas.

Both stores return transactions with the column names of the source files ("Account.1",
"Amount Paid", ...), so the code that builds the agents' evidence never knows which one ran.
Label and sampling columns (Is Laundering, Attempt ID, Pattern Type, weight, seed_from, ...)
are never read here.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import duckdb
import pandas as pd
from pymongo import MongoClient, ReturnDocument
from pymongo.errors import PyMongoError

from clear import config
from clear.decisions import AnalystDecision

Transaction = dict[str, Any]
Review = dict[str, Any]  # one completed review as a JSON-ready document; chat_tools.py builds it

AML_DATA = config.ROOT / "modelling" / "data" / "processed"
SAMPLE_DIR = AML_DATA / "sample" / "group"  # the subsample the model uses, in three files
SAMPLE_FILES = tuple(SAMPLE_DIR / f"{split}.parquet" for split in ("train", "val", "test"))
FX_PATH = AML_DATA / "preprocessed" / "fx_table.csv"  # units of each currency per US dollar
DATABASE = "clear"

# The fields agents may see, with the column names of the source files. Every store returns these.
OUTPUT_COLUMNS = (
    "Timestamp",
    "From Bank",
    "To Bank",
    "Account",
    "Account.1",
    "Amount Paid",
    "Amount Received",
    "Payment Format",
    "Payment Currency",
    "Receiving Currency",
    "Bank Name_from",
    "Bank Name_to",
    "Country_from",
    "Country_to",
)
# Column in the files -> field in MongoDB: snake_case, because MongoDB reads a dot as a path.
# "From Bank" and "Account" are not stored: acct_from already holds them, as "bank:account".
MONGO_FIELDS = {
    "Timestamp": "timestamp",
    "acct_from": "acct_from",
    "acct_to": "acct_to",
    "Amount Paid": "amount_paid",
    "Amount Received": "amount_received",
    "Payment Format": "payment_format",
    "Payment Currency": "payment_currency",
    "Receiving Currency": "receiving_currency",
    "Bank Name_from": "bank_name_from",
    "Bank Name_to": "bank_name_to",
    "Country_from": "country_from",
    "Country_to": "country_to",
}

# What a tool catches when the data cannot be reached, so the agent gets an error, not a crash.
STORE_ERRORS = (OSError, sqlite3.Error, duckdb.Error, PyMongoError)


class Store(Protocol):
    """What the agents ask of the data, wherever it is kept."""

    def alert_transaction(self, row_id: int, alert: Mapping[str, Any]) -> Transaction:
        """The alert's own transaction. LookupError unless exactly one matches."""
        ...

    def history(
        self, sender: str, receiver: str, start: pd.Timestamp, end: pd.Timestamp, limit: int
    ) -> tuple[list[Transaction], bool]:
        """Transfers from start (inclusive) to end (exclusive) with either account on either
        side, newest first, at most limit; and whether rows were left out."""
        ...

    def latest_decision(self, row_id: int) -> AnalystDecision | None: ...

    def current_decisions(self) -> dict[int, str]:
        """The newest decision value of every alert that has one, by row_id, in one read:
        the alert list shows a status for each of its alerts."""
        ...

    def add_decision(self, decision: AnalystDecision) -> None:
        """Append, never edit: the newest decision is the current one."""
        ...

    def analyst_labels(self) -> tuple[str, ...]:
        """Stable identifiers for decisions and dashboard filters."""
        ...

    def decision_history(self) -> list[AnalystDecision]:
        """Every decision ever saved, oldest first, including replaced ones: the dashboard
        counts the decisions made in a period, not only each alert's current one."""
        ...
    def latest_review(self, row_id: int) -> Review | None:
        """The newest completed review of the alert, or None if it was never reviewed."""
        ...

    def add_review(self, review: Mapping[str, Any]) -> None:
        """Append a completed review, keyed by its "row_id". Never edit: the newest is current."""
        ...


# ------------------------------------------------------------------ local files


def fx_rates(path: Path = FX_PATH) -> dict[str, float]:
    """Units of each currency per US dollar, from the preprocessing FX table; empty if absent."""
    if not path.is_file():
        return {}
    rates = pd.read_csv(path)
    if not {"currency", "units_per_usd"}.issubset(rates.columns):
        raise ValueError("The FX table must have the columns currency and units_per_usd.")
    return {str(row.currency): float(row.units_per_usd) for row in rates.itertuples()}


def same_usd_amount(amount_paid: float, currency: str, amount_usd: float, rates) -> bool:
    """Whether a paid amount is the prepared USD amount, within a relative 1e-6."""
    units_per_usd = rates.get(currency)
    if not units_per_usd:
        return False
    return abs(amount_paid / units_per_usd - amount_usd) <= max(1e-6, abs(amount_usd) * 1e-6)


def _sql_path(path: Path) -> str:
    return str(Path(path).resolve()).replace("'", "''")  # a quote in a path would end the string


_SELECT = ", ".join(f'"{column}"' for column in OUTPUT_COLUMNS)


class ParquetStore:
    """Transactions in Parquet files, read with DuckDB without loading them whole; decisions and
    reviews in a SQLite file. Used when MONGODB_URI is not set, and by the tests."""

    def __init__(
        self,
        files: Sequence[Path] = SAMPLE_FILES,
        fx_path: Path = FX_PATH,
        decisions_path: Path | None = None,
        *,
        analyst_labels: Sequence[str] = (),
    ) -> None:
        # Offline callers supply their own labels. This store cannot authenticate users.
        self._analyst_labels = tuple(analyst_labels)
        self.files = tuple(Path(path) for path in files)
        self.fx_path = Path(fx_path)
        self.decisions_path = Path(decisions_path or config.DECISIONS_DB_PATH)

    def _source(self) -> str:
        missing = [path for path in self.files if not path.is_file()]
        if missing:  # the service reports a missing source instead of an empty history
            raise FileNotFoundError(f"Transaction data is missing: {missing[0]}")
        paths = ", ".join(f"'{_sql_path(path)}'" for path in self.files)
        return f"read_parquet([{paths}])"

    def alert_transaction(self, row_id: int, alert: Mapping[str, Any]) -> Transaction:
        # The files have no row_id: match the alert's time, accounts and format, then its amount.
        from_bank, from_account = str(alert["acct_from"]).split(":", 1)
        to_bank, to_account = str(alert["acct_to"]).split(":", 1)
        query = (
            f"SELECT {_SELECT} FROM {self._source()} "
            'WHERE "Timestamp" = ? AND CAST("From Bank" AS VARCHAR) = ? AND "Account" = ? '
            'AND CAST("To Bank" AS VARCHAR) = ? AND "Account.1" = ? AND "Payment Format" = ?'
        )
        values = [
            pd.Timestamp(alert["Timestamp"]).to_pydatetime(),
            from_bank,
            from_account,
            to_bank,
            to_account,
            str(alert["Payment Format"]),
        ]
        with duckdb.connect(database=":memory:") as connection:
            rows = connection.execute(query, values).fetchdf().to_dict(orient="records")
        amount_usd = alert.get("amount_usd")
        rates = fx_rates(self.fx_path)
        # Two transfers at the same time between the same accounts: the amount tells them apart.
        if amount_usd is not None and rates and len(rows) > 1:
            rows = [
                row
                for row in rows
                if same_usd_amount(
                    row["Amount Paid"], row["Payment Currency"], float(amount_usd), rates
                )
            ]
        if len(rows) != 1:  # never attach the wrong transaction to an alert
            raise LookupError(f"Expected one source row for alert {row_id}, found {len(rows)}.")
        return rows[0]

    def history(self, sender, receiver, start, end, limit):
        query = (
            f"SELECT {_SELECT} FROM {self._source()} "
            'WHERE "Timestamp" >= ? AND "Timestamp" < ? '
            'AND ((CAST("From Bank" AS VARCHAR) || \':\' || "Account") IN (?, ?) '
            'OR (CAST("To Bank" AS VARCHAR) || \':\' || "Account.1") IN (?, ?)) '
            # Ties broken as MongoStore breaks them, so both stores cut a long history alike.
            'ORDER BY "Timestamp" DESC, '
            'CAST("From Bank" AS VARCHAR) || \':\' || "Account", '
            'CAST("To Bank" AS VARCHAR) || \':\' || "Account.1", '
            '"Amount Paid", "Amount Received", "Payment Format", "Payment Currency", '
            '"Receiving Currency" LIMIT ?'
        )
        values = [
            pd.Timestamp(start).to_pydatetime(),
            pd.Timestamp(end).to_pydatetime(),
            sender,
            receiver,
            sender,
            receiver,
            limit + 1,  # one extra row tells if any were left out
        ]
        with duckdb.connect(database=":memory:") as connection:
            rows = connection.execute(query, values).fetchdf().to_dict(orient="records")
        return rows[:limit], len(rows) > limit

    def _connect(self) -> sqlite3.Connection:
        self.decisions_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.decisions_path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS analyst_decisions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "row_id INTEGER NOT NULL, "
            "decision TEXT NOT NULL, "
            "note TEXT NOT NULL, "
            "recorded_at TEXT NOT NULL, "
            "analyst TEXT NOT NULL DEFAULT '')"
        )
        # A file made before analysts were recorded has no analyst column: add it. Its earlier
        # decisions keep an empty analyst, shown as UNKNOWN_ANALYST.
        columns = {row[1] for row in connection.execute("PRAGMA table_info(analyst_decisions)")}
        if "analyst" not in columns:
            connection.execute(
                "ALTER TABLE analyst_decisions ADD COLUMN analyst TEXT NOT NULL DEFAULT ''"
            )
        connection.execute(  # one row per review: the document as JSON text
            "CREATE TABLE IF NOT EXISTS reviews ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "row_id INTEGER NOT NULL, "
            "review TEXT NOT NULL)"
        )
        return connection

    def latest_decision(self, row_id: int) -> AnalystDecision | None:
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                "SELECT row_id, decision, note, recorded_at, analyst FROM analyst_decisions "
                "WHERE row_id = ? ORDER BY id DESC LIMIT 1",  # the newest row is the current one
                (row_id,),
            ).fetchone()
        return AnalystDecision(*row) if row else None

    def current_decisions(self) -> dict[int, str]:
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                "SELECT row_id, decision FROM analyst_decisions AS d "
                "WHERE id = (SELECT MAX(id) FROM analyst_decisions WHERE row_id = d.row_id)"
            ).fetchall()
        return {int(row_id): decision for row_id, decision in rows}

    def analyst_labels(self) -> tuple[str, ...]:
        return self._analyst_labels

    def decision_history(self) -> list[AnalystDecision]:
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                "SELECT row_id, decision, note, recorded_at, analyst FROM analyst_decisions "
                "ORDER BY id"  # the order they were saved in, as MongoStore orders by seq
            ).fetchall()
        return [AnalystDecision(*row) for row in rows]

    def add_decision(self, decision: AnalystDecision) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO analyst_decisions (row_id, decision, note, recorded_at, analyst) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    decision.row_id,
                    decision.decision,
                    decision.note,
                    decision.recorded_at,
                    decision.analyst,
                ),
            )

    def latest_review(self, row_id: int) -> Review | None:
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                "SELECT review FROM reviews WHERE row_id = ? ORDER BY id DESC LIMIT 1", (row_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def add_review(self, review: Mapping[str, Any]) -> None:
        text = json.dumps(review, ensure_ascii=False)  # fails before writing if not JSON-ready
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO reviews (row_id, review) VALUES (?, ?)", (_row_id(review), text)
            )


# ------------------------------------------------------------------ MongoDB


def to_mongo(row: Mapping[str, Any]) -> dict[str, Any]:
    """A source row as a MongoDB document: MONGO_FIELDS only, so no label can slip in."""
    document = {field: row[column] for column, field in MONGO_FIELDS.items()}
    document["timestamp"] = pd.Timestamp(document["timestamp"]).to_pydatetime()
    return document


def from_mongo(document: Mapping[str, Any]) -> Transaction:
    """A MongoDB document with the source files' column names, as ParquetStore returns it."""
    row = {column: document.get(field) for column, field in MONGO_FIELDS.items()}
    row["Timestamp"] = pd.Timestamp(row["Timestamp"])
    from_bank, row["Account"] = str(row.pop("acct_from")).split(":", 1)
    to_bank, row["Account.1"] = str(row.pop("acct_to")).split(":", 1)
    row["From Bank"], row["To Bank"] = int(from_bank), int(to_bank)
    return {column: row[column] for column in OUTPUT_COLUMNS}


class MongoStore:
    """Transactions, decisions and reviews in MongoDB, one document each, in the database "clear".
    scripts/load_transactions.py fills the transactions once; the app only reads them.

    Reads and single-document writes that fail on a network error are retried once by the
    driver (retryReads and retryWrites, on by default); a retried write is never applied twice.
    """

    def __init__(self, uri: str, database: str = DATABASE) -> None:
        # One client per store: it pools connections. 5 s to find the server, not the default 30.
        self.client: MongoClient[dict[str, Any]] = MongoClient(uri, serverSelectionTimeoutMS=5000)
        self.users = self.client[database]["users"]
        self.transactions = self.client[database]["transactions"]
        self.decisions = self.client[database]["analyst_decisions"]
        self.reviews = self.client[database]["reviews"]
        self.counters = self.client[database]["counters"]  # the next numbers, kept apart

    def alert_transaction(self, row_id: int, alert: Mapping[str, Any]) -> Transaction:
        document = self.transactions.find_one({"row_id": row_id}, {"_id": 0})
        if document is None:
            raise LookupError(f"No source transaction with row_id={row_id}.")
        row = from_mongo(document)
        same = (  # a row_id loaded from another dataset would point at the wrong transfer
            row["Timestamp"] == pd.Timestamp(alert["Timestamp"])
            and document["acct_from"] == str(alert["acct_from"])
            and document["acct_to"] == str(alert["acct_to"])
        )
        if not same:
            raise LookupError(
                f"The stored transaction for row_id={row_id} does not match the alert."
            )
        return row

    def history(self, sender, receiver, start, end, limit):
        accounts = [sender, receiver]
        query = {
            "timestamp": {"$gte": _datetime(start), "$lt": _datetime(end)},
            "$or": [{"acct_from": {"$in": accounts}}, {"acct_to": {"$in": accounts}}],
        }
        order = [
            ("timestamp", -1),
            ("acct_from", 1),
            ("acct_to", 1),
            ("amount_paid", 1),
            ("amount_received", 1),
            ("payment_format", 1),
            ("payment_currency", 1),
            ("receiving_currency", 1),
        ]
        documents = list(self.transactions.find(query, {"_id": 0}).sort(order).limit(limit + 1))
        return [from_mongo(document) for document in documents[:limit]], len(documents) > limit

    def latest_decision(self, row_id: int) -> AnalystDecision | None:
        # A decision saved before analysts were recorded has no analyst field: the dataclass
        # default (empty) fills it. New decisions store it, as add_decision saves every field.
        document = self.decisions.find_one(
            {"row_id": row_id}, {"_id": 0, "seq": 0}, sort=[("seq", -1)]
        )
        return AnalystDecision(**document) if document else None

    def current_decisions(self) -> dict[int, str]:
        newest_first = [  # the index (row_id, seq desc) serves the sort
            {"$sort": {"row_id": 1, "seq": -1}},
            {"$group": {"_id": "$row_id", "decision": {"$first": "$decision"}}},
        ]
        return {
            int(document["_id"]): document["decision"]
            for document in self.decisions.aggregate(newest_first)
        }

    def analyst_labels(self) -> tuple[str, ...]:
        # Include inactive analysts so their past decisions remain visible.
        labels = self.users.distinct("analyst_label")
        return tuple(sorted(label for label in labels if isinstance(label, str) and label.strip()))

    def decision_history(self) -> list[AnalystDecision]:
        documents = self.decisions.find({}, {"_id": 0, "seq": 0}).sort("seq", 1)
        return [AnalystDecision(**document) for document in documents]

    def add_decision(self, decision: AnalystDecision) -> None:
        # A counter, not the time: two decisions in the same second still have an order.
        self.decisions.insert_one({"seq": self._next("analyst_decisions"), **asdict(decision)})

    def latest_review(self, row_id: int) -> Review | None:
        return self.reviews.find_one({"row_id": row_id}, {"_id": 0, "seq": 0}, sort=[("seq", -1)])

    def add_review(self, review: Mapping[str, Any]) -> None:
        # Reviews are rare (each costs many model calls), so making sure of the index here is
        # cheap; it does nothing once the index exists.
        row_id = _row_id(review)  # refuse a bad review before it uses up a number
        self.reviews.create_index([("row_id", 1), ("seq", -1)])
        # A new dict: insert_one would add "_id" to the caller's document.
        self.reviews.insert_one({"seq": self._next("reviews"), **review, "row_id": row_id})

    def _next(self, name: str) -> int:
        counter = self.counters.find_one_and_update(
            {"_id": name},
            {"$inc": {"next": 1}},
            upsert=True,  # the first document ever creates the counter
            return_document=ReturnDocument.AFTER,
        )
        return counter["next"]


def _row_id(review: Mapping[str, Any]) -> int:
    row_id = review.get("row_id")
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise TypeError("A review needs an integer row_id.")
    return row_id


def _datetime(value) -> datetime:
    return pd.Timestamp(value).to_pydatetime()


def make_store() -> Store:
    """MongoDB when MONGODB_URI is set, the local files otherwise. The agents never know which."""
    if config.MONGODB_URI:
        return MongoStore(config.MONGODB_URI)
    return ParquetStore()
