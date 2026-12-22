# CLEAR architecture

## Layers

Each layer calls only the one below it. Only the bottom layer knows where data is kept, and
only `agents/config.py` reads the environment.

```
aml/app/main.py            Streamlit page: chat, one store and one tool list per browser tab
        |
agents/chat_agent.py       chat loop with an allowlisted set of tools
agents/chat_tools.py       list_alerts, get_alert_details, review_alert, search_regulations,
        |                  record_analyst_decision; turn failures into error results
agents/service.py          score the alert's day, collect its evidence, build the case
        |                  (case_data, case_context, regulation_retriever)
agents/orchestrator.py     prosecution, defense and mediator, with read-only
        |                  investigation_tools and validated evidence citations (contracts, llm)
agents/store.py            the only code that reads or writes transactions and decisions
        |
MongoDB Atlas (MONGODB_URI set)   or   local Parquet + SQLite (MONGODB_URI empty)
```

`agents/decisions.py` holds the rules for a decision (allowed values, note length, UTC time);
the store only keeps it. `agents/tracing.py` sends traces to Langfuse when its keys are set.

## The store

`Store` is a `Protocol` with six methods:

| Method | What it returns |
|---|---|
| `alert_transaction(row_id, alert)` | The alert's own transfer. `LookupError` unless exactly one matches. |
| `history(sender, receiver, start, end, limit)` | Transfers in `[start, end)` with either account on either side, newest first, at most `limit`, and whether any were left out. |
| `latest_decision(row_id)` | The newest decision for the alert, or `None`. |
| `current_decisions()` | The newest decision of every alert that has one, in one read, for the alert list's statuses. |
| `add_decision(decision)` | Appends a decision. Nothing is edited or deleted. |
| `decision_history()` | Every decision ever saved, oldest first, including replaced ones, for the Analyst activity dashboard. |

Two classes implement it, and `make_store()` picks one from `config.MONGODB_URI`:

- **`MongoStore`**: database `clear`, one document per transfer in `transactions` and one per
  decision in `analyst_decisions`. Field names are snake_case, because MongoDB reads a dot as
  a path and the source has `Account.1`. The store converts them back to the source column
  names, so callers see the same rows from either store. Decisions are ordered by a counter
  document (`counters`), not by time, so two decisions in the same second keep their order.
- **`ParquetStore`**: the subsample files under `aml/data/processed/sample/group/`, queried with
  DuckDB without loading them whole, and a SQLite file for decisions. Used without
  `MONGODB_URI` and by the tests.

Both break ties between transfers at the same second in the same order (accounts, then amounts,
format and currencies), so a history cut at 20 rows is the same from either store.
`agents/tests/test_store_mongo.py` checks this against a real database.

Indexes in Atlas: `(acct_from, timestamp desc)` and `(acct_to, timestamp desc)` serve the
history query, which asks for either account on either side within a time window; `row_id`
(unique, for transfers that have one) finds an alert's transfer; and `(row_id, seq desc)` finds
an alert's newest decision.

## Why MongoDB

Streamlit Community Cloud runs the app from the git repository on a disk that is reset on every
deploy and reboot. The transaction files (`aml/data/`, hundreds of MB) are not in git, and
decisions written to a local file would be lost. Atlas keeps both outside the server. A
document per transfer fits the data: the history lookup is a filtered, sorted read by account
and time, which two compound indexes answer without scanning.

What the app needs to score an alert's day is small and does not change while it runs, so it is
committed in `aml/serving/` (43 MB, without labels) instead of being stored in Atlas.

## Trade-offs

- **The subsample, not the full dataset.** The 5 million joined transfers would not fit in the
  free tier's 512 MB; the model's account-based subsample (750,045 transfers) takes about
  133 MB including indexes. The cost is coverage: history is complete for the sampled (seed)
  accounts only. Every coverage note the agents receive says so, and an empty history is never
  presented as proof that no transfer happened.
- **No labels in the database.** Only the fields in `store.MONGO_FIELDS` are copied: no
  `Is Laundering`, `Attempt ID`, `Pattern Type`, `weight`, `seed_from`, `seed_to` or split
  column. The agents cannot see what the model was trained to predict.
- **One code path for both stores.** The local store keeps the project runnable and testable
  without a network or an account; the price is two implementations of six methods, kept
  equal by a test.
- **Load once, read only.** `scripts/load_transactions.py` fills `transactions` from a computer
  that has the data; the app never writes transactions. Only decisions are written at run time.

## Failures

- `MongoClient` waits at most 5 seconds to find the server (`serverSelectionTimeoutMS`), not the
  default 30, so an unreachable database turns into an error quickly.
- The driver retries a read, and a single-document write, once after a network error
  (`retryReads`, `retryWrites`, on by default). A retried write is never applied twice.
- What is left reaches the tools as one of `store.STORE_ERRORS` (`OSError`, `sqlite3.Error`,
  `duckdb.Error`, `PyMongoError`). Each tool catches them and returns an error the assistant or
  reviewer can report, instead of crashing the page.
- A missing local data file is reported as missing source data, not as an empty history.
