"""Load the model's transaction subsample into MongoDB Atlas, once, from a computer that has it.
The app on Streamlit Community Cloud then reads the transactions from Atlas, as clear/store.py's
MongoStore. Each transaction is stored once, whatever split it is in, with only the fields in
store.MONGO_FIELDS: no label or sampling column is even read. Needs MONGODB_URI, and the files
modelling/data/processed/sample/group/*.parquet and preprocessed/*_meta.parquet. From the project folder:
    uv run python scripts/load_transactions.py --dry-run    # builds every document, sends nothing
    uv run python scripts/load_transactions.py              # loads, only into an empty collection
    uv run python scripts/load_transactions.py --replace    # drops the transactions and reloads
"""

import argparse
import time

import bson
import pandas as pd
import pyarrow.parquet as pq
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.errors import AutoReconnect, BulkWriteError

from clear import config, store

BATCH = 10_000  # documents per insert_many
PAUSE = 0.5  # seconds between batches: the free tier allows 100 operations a second
ATTEMPTS = 5  # tries per batch when the connection drops
FREE_TIER_MB = 512
META_FILES = [
    store.AML_DATA / "preprocessed" / f"{split}_meta.parquet" for split in ("train", "val", "test")
]
KEY = ["Timestamp", "acct_from", "acct_to", "Payment Format"]
COLUMNS = list(dict.fromkeys(["Timestamp", *store.MONGO_FIELDS]))  # the only columns read


def row_ids() -> pd.DataFrame:
    """The row_id of each prepared transaction, with what identifies it in the subsample. The
    subsample has no row_id: it is a row's position in the full 5M-row file."""
    meta = pd.concat(
        [pd.read_parquet(path, columns=["row_id", *KEY, "amount_usd"]) for path in META_FILES],
        ignore_index=True,
    )
    if not meta["row_id"].is_unique:
        raise SystemExit("A row_id appears twice in the meta files.")
    return meta


def documents(batch: pd.DataFrame, meta: pd.DataFrame, rates: dict[str, float]) -> list[dict]:
    """The batch's rows as documents, each with its row_id when one prepared row matches it.
    Self-transfers have none: the model never scores them, so they are never alerts."""
    batch = batch.reset_index(drop=True)
    candidates = batch.reset_index().merge(meta, on=KEY, how="inner")
    same = [
        store.same_usd_amount(paid, currency, usd, rates)
        for paid, currency, usd in zip(
            candidates["Amount Paid"], candidates["Payment Currency"], candidates["amount_usd"],
            strict=True,
        )
    ]
    matched = candidates.loc[same]
    if matched["index"].duplicated().any():
        raise SystemExit("A transaction matches two row_ids: the load would be ambiguous.")
    ids = dict(zip(matched["index"], matched["row_id"], strict=True))
    result = []
    for index, row in enumerate(batch.to_dict(orient="records")):
        document = store.to_mongo(row)
        if index in ids:
            document["row_id"] = int(ids[index])
        result.append(document)
    return result


def insert(transactions: Collection, docs: list[dict]) -> None:
    """Insert one batch, trying again when the connection drops (AutoReconnect: a network error
    or a busy free tier). The driver gave each document its _id on the first try, so a document
    that already arrived fails again only with a duplicate key (code 11000), which is ignored."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            # Unordered: a document that fails does not stop the others in its batch.
            transactions.insert_many(docs, ordered=False)
            return
        except BulkWriteError as error:
            details = error.details
            if details.get("writeConcernErrors") or any(
                e["code"] != 11000 for e in details.get("writeErrors", [])
            ):
                raise
            return  # only documents that the try before had already inserted
        except AutoReconnect:
            if attempt == ATTEMPTS:
                raise SystemExit(
                    "Atlas stopped answering. Check the connection, then run again with --replace."
                ) from None
            wait = 2**attempt  # 2, 4, 8, 16 s: give the server time to recover
            print(f"\nConnection lost; trying this batch again in {wait} s.", flush=True)
            time.sleep(wait)


def megabytes(n: float) -> str:
    return f"{n / 1e6:,.1f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true", help="build the documents, send nothing")
    parser.add_argument("--replace", action="store_true", help="drop the transactions first")
    args = parser.parse_args()

    missing = [path for path in [*store.SAMPLE_FILES, *META_FILES] if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing {missing[0]}: run the AML pipeline (README.md) first.")
    rates = store.fx_rates()
    if not rates:
        raise SystemExit(f"Missing the FX table {store.FX_PATH}: run the preprocessing first.")
    meta = row_ids()

    transactions = None
    if not args.dry_run:
        if not config.MONGODB_URI:
            raise SystemExit(
                "Set MONGODB_URI in .env: the transactions are loaded into MongoDB Atlas."
            )
        client: MongoClient = MongoClient(config.MONGODB_URI, serverSelectionTimeoutMS=5000)
        database = client[store.DATABASE]
        if args.replace:
            database.drop_collection("transactions")  # the decisions are never touched
        transactions = database["transactions"]
        if transactions.estimated_document_count():
            raise SystemExit(
                "The transactions are already loaded. Pass --replace to load them again."
            )

    total = with_row_id = size = 0
    for path in store.SAMPLE_FILES:
        for part in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=COLUMNS):
            docs = documents(part.to_pandas(), meta, rates)
            total += len(docs)
            with_row_id += sum("row_id" in doc for doc in docs)
            if transactions is None:
                size += sum(len(bson.encode(doc)) for doc in docs)
            else:
                insert(transactions, docs)
                time.sleep(PAUSE)
            print(f"\r{path.name}: {total:,} documents", end="", flush=True)
    print()

    # Every prepared transaction must have found its row exactly once, or alerts would be lost.
    if with_row_id != len(meta):
        raise SystemExit(
            f"Only {with_row_id:,} of {len(meta):,} row_ids were matched. Check the files."
        )
    print(f"{total:,} transactions, {with_row_id:,} with a row_id.")

    if transactions is None:
        print(f"Dry run: about {megabytes(size)} of documents, before compression and indexes.")
        return

    # Indexes after the load, which is faster than keeping them up to date during it.
    transactions.create_index([("acct_from", 1), ("timestamp", -1)])  # an account's history
    transactions.create_index([("acct_to", 1), ("timestamp", -1)])
    transactions.create_index(  # the alert's own transaction; self-transfers have no row_id
        "row_id", unique=True, partialFilterExpression={"row_id": {"$exists": True}}
    )
    database["analyst_decisions"].create_index([("row_id", 1), ("seq", -1)])  # the current decision

    stored_count = transactions.count_documents({})
    if stored_count != total:  # a lost or doubled batch would make the history wrong
        raise SystemExit(
            f"Atlas holds {stored_count:,} documents, not {total:,}: run with --replace."
        )

    stats = database.command("dbStats")
    stored = stats["storageSize"] + stats["indexSize"]
    print(
        f"In Atlas: {stored_count:,} documents; data {megabytes(stats['dataSize'])}, "
        f"on disk {megabytes(stats['storageSize'])} + indexes {megabytes(stats['indexSize'])} "
        f"= {megabytes(stored)} of the free tier's {FREE_TIER_MB} MB."
    )


if __name__ == "__main__":
    main()
