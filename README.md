# CLEAR - Collaborative Laundering Evidence & Alert Review

CLEAR is a decision-support platform for AML (Anti-Money Laundering) compliance analysts.
A transaction-scoring machine learning model filters daily alerts, and a collaborative multi-agent LLM layer reviews flagged transactions, debates opposing perspectives (prosecution vs. defense), and validates evidence citations.

## How it works

1. `alerts_model` processes IBM AML transaction data and scores daily alerts with a trained LightGBM model.
2. `agents.service.review_alert(row_id, store=...)` retrieves the alert, computes feature contributions, reads the alert's transaction history from the store (see [Where the data lives](#where-the-data-lives)), and builds a sanitized `CaseContext`.
3. `agents.orchestrator.review_case` runs the prosecution and defense reviewers on the evidence.
4. `agents.contracts.validate_report` verifies that every finding cites exact, valid evidence IDs.
5. Structured reports are delivered to the analyst interface.

## Quickstart

```powershell
# 1. Install dependencies with uv
uv sync

# 2. Configure environment
# Copy .env.example to .env and insert your API key
copy .env.example .env

# 3. Run tests
uv run pytest
```

`uv run pytest` needs no internet, API key or database: the tests use a scripted model and
small example data, and skip the MongoDB tests when `MONGODB_URI` is not set.

## Run the app

```bash
uv run streamlit run aml/app/main.py
```

### Analyst sign-in

Before the first run, configure the five password hashes in your private root `.env`.
For a shared installation, get the hashes from the team through a private channel.
For an independent installation, generate passwords once in a private terminal:

```powershell
uv run python -m scripts.setup_login
```

The command prints only newly generated passwords and stores salted scrypt hashes.
Save the passwords in a password manager and share each one privately with its owner.
Restart Streamlit after configuration changes. Missing or invalid hashes disable sign-in
for the affected account. Never commit credentials or paste them into chat or logs.

| Username | Hash variable | Decision label |
|---|---|---|
| mariana.martins | MARIANA_PASSWORD_HASH | Mariana |
| joana.martins | JOANA_PASSWORD_HASH | Joana |
| maiara.almada | MAIARA_PASSWORD_HASH | Maiara |
| daniyal.ahmad | DANIYAL_PASSWORD_HASH | Daniyal |
| demo | DEMO_PASSWORD_HASH | Demo |

If you override `ANALYSTS`, include each enabled decision label, including `Demo`.
All accounts have full access. Demo decisions affect the audit trail and dashboards,
and the demo account can make paid model calls.

**Forgot password?** opens an email draft to CLEAR support. After verifying the requester,
the operator can run `uv run python -m scripts.setup_login --reset demo` (replace `demo`
with the target username). Update the matching hash on all installations, restart them
and deliver the new password privately. Never request the old password by email.

Use the initials menu to sign out and clear the session. Refreshing the page requires
a new login. This prototype allows unlimited attempts. Restrict access to trusted users
and add rate limiting before public deployment.

**Personal data.** CLEAR records the analyst's short name on each
decision they save, needed to know who decided what. It is kept with the decision, which is
never edited or deleted, as an audit trail. The transactions are the synthetic IBM AML dataset.

## Dashboards

The **Dashboards** menu has two pages. Each chart has a "Show the data" table under it.

- **Analyst activity:** the decisions made in the last hour, 24 hours, 7 or 30 days, for the
  whole team or one analyst: how many were escalated, sent for more information or closed,
  over time, by analyst and by alert risk; decisions that changed an earlier one; and the
  most recent decisions (select a row to open the case). Below, the alert queue as it is now.
  Decisions saved before analysts were named count as "Unknown analyst".
- **Transactions:** what the model scored and flagged on the test days (8-10 Sep 2022), by
  day and payment format: counts, flag rate, volume, alerts by risk level, transactions and
  alerts per hour, the share flagged per payment format, and how flagged and other amounts
  spread. These are the test sample's own counts, not weighted up to a bank's volume, and no
  ground-truth column is read: a flag is a reason to review, not proof.

The counting is in `aml/app/dashboard_data.py` (tested in `aml/app/tests/`), the charts in
`aml/app/dashboard_charts.py`. Decision colours follow the review statuses (Escalated red,
In review violet, Closed green), stacked with violet between red and green so that
red-green colour-blind readers can tell them apart.

## Where the data lives

| What | Where | In git |
|---|---|---|
| Transactions (the model's subsample, 750,045 transfers, 1â€“10 Sep 2022) | MongoDB Atlas, `clear.transactions`; or the local files `aml/data/processed/sample/group/*.parquet` | No |
| Analyst decisions | MongoDB Atlas, `clear.analyst_decisions`; or the local SQLite file `data/analyst_decisions.sqlite3` | No |
| Completed agent reviews | MongoDB Atlas, `clear.reviews`; or the same local SQLite file | No |
| What the model needs to score an alert's day, and the list of alerts | `aml/serving/` (meta, features and `alerts.parquet`, without labels) and `aml/models/txn_scorer.joblib` | Yes |
| Regulation corpus | `agents/legislations/` | Yes |

`agents/store.py` is the only code that reads or writes transactions, decisions and reviews.
`make_store()` returns a `MongoStore` when `MONGODB_URI` is set and a `ParquetStore` (local
Parquet files read with DuckDB, plus SQLite) when it is not. Both have the same seven methods
and return the same column names, so the agents and tools never know which one ran. The app
makes one store per browser tab, in `st.session_state`.

No label or sampling column (`Is Laundering`, `Attempt ID`, `Pattern Type`, `weight`,
`seed_from`, ...) is stored in MongoDB: the loader copies only the fields listed in
`store.MONGO_FIELDS`. Decisions are appended, never edited: the newest one is the current
decision and the earlier ones stay as an audit trail. Completed reviews are kept the same way:
the assistant reuses a saved review instead of paying for the model calls again, and reads it
with `get_review` to answer follow-up questions (see `docs/ARCHITECTURE.md`, "Saved reviews").

**Limitation.** The database holds the model's account-based subsample, not the full
5-million-row dataset, which would not fit in the free tier's 512 MB. History is complete for
the sampled (seed) accounts only; a counterparty's other transfers may be missing. Every
history the agents receive says so in its coverage note.

**A fresh clone without MongoDB** runs the tests, starts the app, lists alerts and scores them,
because `aml/serving/` is committed. It has no transaction history: `aml/data/` is not in git,
so a review states that the source data is missing instead of presenting an empty history.
Set `MONGODB_URI`, or rebuild `aml/data/` with the notebooks in `aml/notebooks/`.

### Set up MongoDB Atlas

1. Create a free (M0) cluster at <https://www.mongodb.com/atlas>, a database user with read and
   write access, and allow your address under **Network Access**. **Connect > Drivers** gives
   the connection string; fill in the password.
2. In `.env`: `MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/`
3. Load the transactions once, from a computer that has `aml/data/processed/` (built by the
   notebooks):

   ```bash
   uv run python scripts/load_transactions.py --dry-run   # builds the documents, sends nothing
   uv run python scripts/load_transactions.py             # loads into an empty collection
   uv run python scripts/load_transactions.py --replace   # drops the transactions and reloads
   ```

   It loads in batches of 10,000, retries a dropped connection, checks the final count,
   creates the indexes and prints the storage used (about 133 MB of 512 MB). It never touches
   the analyst decisions.
4. `uv run pytest agents/tests/test_store_mongo.py -v` checks the database against the local
   store, in a database of its own (`clear_test`), emptied before and after.

After the preprocessing or the model changes, run
`uv run python scripts/export_serving_files.py` to refresh `aml/serving/`, then commit it.

## Deploy it

Streamlit Community Cloud runs the app from this GitHub repository, free.

1. At <https://share.streamlit.io>, sign in with GitHub and click **Create app**: this
   repository, its branch, and the main file `aml/app/main.py`.
2. In **Advanced settings**, choose Python 3.12 (as in `.python-version`) and paste the secrets
   into **Secrets** as TOML:

   ```toml
   PROVIDER = "anthropic"
   ANTHROPIC_API_KEY = "..."
   MONGODB_URI = "mongodb+srv://..."
   LANGFUSE_PUBLIC_KEY = "pk-lf-..."
   LANGFUSE_SECRET_KEY = "sk-lf-..."
   TRACE_CONTENT = "false"
   ```

   Add the five hash variables above as quoted TOML strings in Secrets too.
   Community Cloud gives them to the app as environment variables, so `agents/config.py`
   reads them as it reads `.env`. Leave out a line you have no value for. Never commit these
   values.
3. In Atlas **Network Access**, allow access from anywhere (`0.0.0.0/0`): the deployed app
   connects from addresses you do not control, so the database user and password protect it.
4. **Deploy.** Community Cloud installs the exact versions in `uv.lock`; the logs are under
   **Manage app**.

What to know:

- The server's disk is reset on every deploy and reboot, and `aml/data/` is not in git. That is
  why transactions, decisions and reviews live in Atlas: without `MONGODB_URI` the deployed app
  has no history, and its decisions and reviews would be lost on the next reboot.
- An app nobody opens for twelve hours goes to sleep. Open it before a demonstration.
- `packages.txt` lists the system packages Community Cloud installs before the app starts:
  `libgomp1`, the OpenMP library LightGBM needs on Linux.
- `aml/app/main.py` puts the repository root on the import path, so `agents` is found
  whether or not Community Cloud installs the project itself.

## Credits

The storage layer follows the course's reference project
[mb-cardoso/expense-agent](https://github.com/mb-cardoso/expense-agent): a `Store` protocol
with a local and a MongoDB implementation chosen by `make_store()`, `config.py` as the only
module that reads the environment, one store per browser tab, and a MongoDB test that runs in
its own database and is skipped without `MONGODB_URI`. The code in `agents/store.py` and
`scripts/` was written for CLEAR.
