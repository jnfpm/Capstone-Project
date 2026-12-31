# Running and maintaining CLEAR

This guide explains how to manage accounts, where the data lives, how to set up the database
and the data, and how to deploy. To install and run CLEAR, see the [README](../README.md).
Run every command from the repository root. The `uv` commands are the same on macOS, Linux
and Windows. Where a command differs, both versions are shown.

## Analyst accounts

Signing in needs `MONGODB_URI` in `.env` and an active account in `clear.users`. Passwords are
stored as scrypt hashes, and a change to an account applies at the analyst's next sign-in.

```bash
uv run python -m scripts.manage_users create example --name "Example Analyst" --label Example
uv run python -m scripts.manage_users reset example
uv run python -m scripts.manage_users --help
```

The first command creates an account, the second sets a new password and the third lists the
other operations (rename, activate, deactivate). The script asks for the password. Send a new
password privately, and never ask for the old one.

The label is stored on every decision, so keep it unique. Renaming an analyst does not change
it, and their past decisions stay linked to them. **Forgot password?** on the sign-in page opens
an email to `CLEAR_FEEDBACK_EMAIL`. Check who is asking before you reset a password.

Every analyst has the same features. The demo account's decisions appear in the dashboards, and
its reviews use paid model calls. Refreshing the page signs the analyst out.

## Where the data lives

| What | Where | In git |
|---|---|---|
| Transactions (750,045 transfers, 1–10 Sep 2022) | MongoDB Atlas `clear.transactions`, or local Parquet files in `modelling/data/processed/sample/group/` | No |
| Analyst accounts | `clear.users` | No |
| Decisions | `clear.analyst_decisions`, or a local SQLite file in `data/` | No |
| Completed reviews | `clear.reviews`, or the same SQLite file | No |
| Scoring model and the data it needs | `modelling/models/txn_scorer.joblib`, `modelling/runtime_data/` | Yes |
| Legal texts | `clear/legislations/` | Yes |

The app and the agents read transactions, and read and save decisions and reviews, through
`clear/store.py`. With `MONGODB_URI` it uses MongoDB, and without it the local files. Both return
the same columns. Three files connect to MongoDB directly: `app/auth.py` checks sign-ins,
`scripts/manage_users.py` manages the accounts, and `scripts/load_transactions.py` loads the
transactions. Decisions and reviews
are only added, never edited or deleted. The newest decision is the current one and the rest
are the audit trail. A saved review is reused, so it costs no new model calls.

No label is stored (`Is Laundering`, `Attempt ID`, `Pattern Type`), because the loader copies
only the fields in `store.MONGO_FIELDS`. The agents cannot see the answer.

**Limitation.** The full dataset (5 million transfers) does not fit in the free 512 MB, so the
database holds the model's sample. History is complete only for the sampled accounts, and every
history the agents receive says so.

### Set up MongoDB Atlas

In Atlas, create a database user with `readWrite` on `clear`, and allow only the addresses you
need under **Network Access**. The current prototype uses one user for the app and the account
script. Separate them before real use. Put the connection string from **Connect > Drivers** in
`.env` as `MONGODB_URI`.

#### Load the transactions

Do this once, from a computer that has the data (see [Rebuild the data](#rebuild-the-data)).
First check the data without sending anything:

```bash
uv run python scripts/load_transactions.py --dry-run
```

If the check passes, load the transactions into the empty collection:

```bash
uv run python scripts/load_transactions.py
```

To delete the transactions already in the database and load them again, add `--replace`. The
loader also creates the indexes. The data takes about 133 MB, and analyst decisions are never
changed.

#### Test the database (optional)

These tests delete collections in `clear_test`. Before you run them, set `MONGODB_URI` in `.env`
to a test database, never the shared one.

macOS and Linux:

```bash
RUN_MONGO_TESTS=1 uv run pytest clear/tests/test_store_mongo.py -v
```

Windows (PowerShell):

```powershell
$env:RUN_MONGO_TESTS = "1"
uv run pytest clear/tests/test_store_mongo.py -v
```

### Rebuild the data

Put the IBM HI-Small transactions, accounts and patterns files in `modelling/data/raw/`, then
run, in this order:

```bash
uv run --locked python modelling/src/join_sql.py
uv run --locked python modelling/src/verify_join.py
uv run --locked --with matplotlib==3.11.2 python modelling/pipeline/02_PREPROCESSING.py
uv run --locked --with matplotlib==3.11.2 python modelling/pipeline/03_MODELLING.py
uv run python scripts/export_runtime_data.py
```

The fourth command retrains the model and replaces the saved model, predictions and reports.
Skip it to keep the current model. The last one refreshes `modelling/runtime_data/`, which you
then commit. The sampling and features are explained in the
[EDA notebook](../modelling/pipeline/01_EDA.ipynb).

## Dashboards

The **Dashboards** menu has two pages, and each chart has a "Show the data" table. **Analyst
activity** shows decisions over the last hour, day, 7 or 30 days, per analyst and by alert risk,
with changed decisions and the current alert queue. **Transactions** shows what the model scored
and flagged on the test days (8–10 Sep 2022). A flag is a reason to review, not proof, and no
label is read.

The counts are in `app/dashboard_data.py` (tested in `app/tests/`) and the charts in
`app/dashboard_charts.py`. The colours can be told apart by red-green colour-blind readers.

## Deploy on Streamlit Community Cloud

The public app is <https://capstone-project-y99to5s9agxejzvjecqcsy.streamlit.app>.

At <https://share.streamlit.io>, sign in with GitHub and create an app from this repository,
branch `main`, file `app/main.py`. Under **Advanced settings**, choose Python 3.12 and add the
secrets below, above any `[section]` header, because only top-level secrets become environment
variables. To change them later, open **Settings > Secrets**, save, then reboot the app, because
`clear/config.py` reads them only when the app starts.

```toml
PROVIDER = "anthropic"
MODEL = "claude-opus-5-5"
CHAT_MODEL = "claude-sonnet-5-5"
ANTHROPIC_API_KEY = "..."
MONGODB_URI = "mongodb+srv://..."
LANGFUSE_PUBLIC_KEY = "pk-lf-..."
LANGFUSE_SECRET_KEY = "sk-lf-..."
TRACE_CONTENT = "true"
```

`MODEL` runs the reviews and `CHAT_MODEL` the assistant, as in the evaluation. Without `MODEL`
the reviews fall back to `claude-haiku-5-5`. The response budget is 8,192 tokens by default.

With `TRACE_CONTENT = "true"`, prompts and answers are kept in Langfuse for 30 days. That is
acceptable because the data is synthetic. Use `"false"` for real customer data
([tracing](TRACING.md)). In Atlas **Network Access**, allow the deployment's addresses, then
deploy. Community Cloud installs the exact versions in `uv.lock`, plus `libgomp1` from
`packages.txt`, which LightGBM needs. The logs are under **Manage app**.

The server's disk is wiped on every deploy and restart, which is why all data lives in Atlas.
The app sleeps after 12 hours without visitors, so open it before a demonstration.
