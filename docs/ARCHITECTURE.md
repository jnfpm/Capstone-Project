# CLEAR architecture

## Layers

The Streamlit entry point is `app/main.py`. The app uses `app/auth.py` to check
credentials against MongoDB before it creates the analyst's store and tools.
The store handles transaction history, decisions and saved reviews. Local Parquet
and SQLite files support offline workflows. Signing in still requires MongoDB.

| Component | Responsibility |
| --- | --- |
| `app/pages/` | Alerts, case details, dashboards and the Assistant interface |
| `clear/agents/chat_agent.py` | Conversation loop and tool selection |
| `clear/tools/chat_tools.py` | Alert search, regulatory search, reviews and analyst decisions |
| `clear/service.py` | Load the saved scorer, score an alert's day and build its case |
| `clear/orchestrator.py` | Coordinate Prosecution, Defense and Mediator in `clear/agents/` |
| `clear/tools/investigation_tools.py` | Read-only access to case evidence and legal passages |
| `clear/tools/mediator_tools.py` | The mediator's read-only checks of the finished debate |
| `clear/store.py` | Read transaction data and persist decisions and completed reviews |
| `clear/evaluation/` | Evaluate the agents and regulatory retrieval |
| `modelling/pipeline/` | Explore data, build features and train the scorer using `modelling/src/` |
| `scripts/` | Prepare runtime data, load transactions, manage users and review individual alerts |

The app reads saved predictions from `modelling/models/test_scores.parquet`.
The service loads `modelling/models/txn_scorer.joblib` and uses `modelling/runtime_data/`
to score transactions. Keep the saved model, predictions and exported files in sync.

`clear/decisions.py` holds the rules for a decision (allowed values, note length, UTC time);
the store only keeps it. `clear/tracing.py` sends traces to Langfuse when its keys are set.

## The store

The `Store` protocol exposes the following methods.

| Method | What it returns |
|---|---|
| `alert_transaction(row_id, alert)` | The alert's own transfer. `LookupError` unless exactly one matches. |
| `history(sender, receiver, start, end, limit)` | Transfers in `[start, end)` with either account on either side, newest first, at most `limit`, and whether any were left out. |
| `latest_decision(row_id)` | The newest decision for the alert, or `None`. |
| `current_decisions()` | The newest decision of every alert that has one, in one read, for the alert list's statuses. |
| `add_decision(decision)` | Appends a decision. Nothing is edited or deleted. |
| `decision_history()` | Every decision ever saved, oldest first, including replaced ones, for the Analyst activity dashboard. |
| `analyst_labels()` | Stable labels from `clear.users`, including inactive analysts, or labels supplied by offline callers. |
| `latest_review(row_id)` | The newest completed review of the alert, as a JSON document, or `None`. |
| `add_review(review)` | Appends a completed review, keyed by its `row_id`. Nothing is edited or deleted. |

Two classes implement it, and `make_store()` picks one from `config.MONGODB_URI`:

- **`MongoStore`**: database `clear`, one document per transfer in `transactions`, one per
  decision in `analyst_decisions` and one per completed review in `reviews`. Field names are snake_case, because MongoDB reads a dot as
  a path and the source has `Account.1`. The store converts them back to the source column
  names, so callers see the same rows from either store. Decisions are ordered by a counter
  document (`counters`), not by time, so two decisions in the same second keep their order;
  reviews use their own counter the same way.
- **`ParquetStore`**: the subsample files under `modelling/data/processed/sample/group/`, queried with
  DuckDB without loading them whole, and a SQLite file for decisions and reviews (the review
  document is kept as JSON text). Used without
  `MONGODB_URI` and by the tests.

Both break ties between transfers at the same second in the same order (accounts, then amounts,
format and currencies), so a history cut at 20 rows is the same from either store.
`clear/tests/test_store_mongo.py` checks this against a real database.

Indexes in Atlas: `(acct_from, timestamp desc)` and `(acct_to, timestamp desc)` serve the
history query, which asks for either account on either side within a time window; `row_id`
(unique, for transfers that have one) finds an alert's transfer; and `(row_id, seq desc)` finds
an alert's newest decision, and in `reviews` its newest review. The review index is created by
`add_review` itself, so an existing database needs no reload.

## Saved reviews

A review makes up to 24 model calls, second attempts included: two independent reports, a
two-round debate and the mediator. The mediator's own checks of the debate, which run once
before its assessment, add up to 6 more (see `docs/TOOLS.md`). `review_alert` (`clear/tools/chat_tools.py`) turns each review into one document with the
reports, every debate turn, the mediator's assessment, the evidence they cite, and when, with
which provider and model, and how the debate ended. A review is **complete** only when the
debate ended in one of its two successful ways (`max_rounds_reached`, `no_pending_objections`)
and the mediator assessed it.

- A complete review is appended to the store. The next request for the same alert, in any tab
  or after a restart, returns it with no model calls; `get_review` reads it to answer questions
  about a review already done.
- An incomplete review (the debate stopped on an API or validation error) is shown with
  `complete: false`, the stage where it stopped and only the turns that passed validation. It
  is never saved, so a saved review is always a whole one and asking again runs a new review.
- A saved review is reused even if the model in `.env` changes later; the document records the
  model that wrote it.

This is not the same as tracing. Langfuse records every model call for the team to debug,
keeps it for 30 days and can hide the content (`TRACE_CONTENT=false`); the app cannot look a
review up there by alert. The `reviews` collection is application data the analyst and the
assistant read by `row_id`.

## Why MongoDB

Streamlit Community Cloud runs the app from the git repository on a disk that is reset on every
deploy and reboot. The transaction files (`modelling/data/`, hundreds of MB) are not in git, and
decisions written to a local file would be lost. Atlas keeps both outside the server. A
document per transfer fits the data: the history lookup is a filtered, sorted read by account
and time, which two compound indexes answer without scanning.

What the app needs to score an alert's day is small and does not change while it runs, so it is
committed in `modelling/runtime_data/` (43 MB, without labels) instead of being stored in Atlas.

## Trade-offs

- **The subsample, not the full dataset.** The 5 million joined transfers would not fit in the
  free tier's 512 MB; the model's account-based subsample (750,045 transfers) takes about
  133 MB including indexes. The cost is coverage: history is complete for the sampled (seed)
  accounts only. Every coverage note the agents receive says so, and an empty history is never
  presented as proof that no transfer happened.
- **No labels in the database.** Only the fields in `store.MONGO_FIELDS` are copied: no
  `Is Laundering`, `Attempt ID`, `Pattern Type`, `weight`, `seed_from`, `seed_to` or split
  column. The agents cannot see what the model was trained to predict.
- **One code path for both stores.** Local files let tests and agent scripts run offline.
  Signing in to the app always requires MongoDB.
- **Load once, read only.** `scripts/load_transactions.py` fills `transactions` from a computer
  that has the data; the app never writes transactions. Only decisions and completed reviews
  are written at run time.
- **Reviews are reused, not refreshed.** Reusing the saved review saves the model calls and
  keeps one answer per alert, but a review stays as the model and prompts of its day wrote it.
  Measuring whether new prompts do better is the evaluation set's job (`clear/evaluation/`).

## Failures

- `MongoClient` waits at most 5 seconds to find the server (`serverSelectionTimeoutMS`), not the
  default 30, so an unreachable database turns into an error quickly.
- The driver retries a read, and a single-document write, once after a network error
  (`retryReads`, `retryWrites`, on by default). A retried write is never applied twice.
- What is left reaches the tools as one of `store.STORE_ERRORS` (`OSError`, `sqlite3.Error`,
  `duckdb.Error`, `PyMongoError`). Each tool catches them and returns an error the assistant or
  reviewer can report, instead of crashing the page.
- A missing local data file is reported as missing source data, not as an empty history.
