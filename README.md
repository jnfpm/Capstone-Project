# CLEAR - Collaborative Laundering Evidence & Alert Review

CLEAR is a decision-support platform for AML (Anti-Money Laundering) compliance analysts.
A transaction-scoring machine learning model filters daily alerts, and a collaborative multi-agent LLM layer reviews flagged transactions, debates opposing perspectives (prosecution vs. defense), and validates evidence citations.

**Live app:** <https://capstone-project-y99to5s9agxejzvjecqcsy.streamlit.app>

## Project structure

| Directory | Purpose |
| --- | --- |
| [app](app/) | Streamlit entry point, pages, assets and interface tests |
| [clear](clear/README.md) | Review service, orchestration, data access, configuration and tests |
| [clear/agents](clear/agents/) | Assistant, Prosecution, Defense and Mediator |
| [clear/tools](clear/tools/) | Tools for the Assistant and investigators |
| [clear/evaluation](clear/evaluation/) | Agent evaluations and regulatory retrieval benchmark |
| [modelling](modelling/) | EDA, preprocessing, training, saved models, runtime data and reports |
| [scripts](scripts/) | Transaction loading, user management, runtime data exports and individual reviews |
| [docs](docs/ARCHITECTURE.md) | Architecture, tools, tracing and project documents |

Use the [project proposal](docs/proposals/CapstoneProjectProposal.pdf) and
[handbook](docs/proposals/Capstone_Handbook.pdf) for the original project scope.

## How it works

1. `modelling/pipeline/03_MODELLING.py` processes IBM AML transaction data and scores daily alerts with a trained LightGBM model.
2. `clear.service.review_alert(row_id, store=...)` retrieves the alert, computes feature contributions, reads the alert's transaction history from the store (see [Where the data lives](#where-the-data-lives)), and builds a sanitized `CaseContext`.
3. `clear.orchestrator.run_mediated_debate` runs the review. Prosecution and defense each investigate the case with their own tools and write an independent report. They then debate in up to two rounds. Finally the mediator checks the debate with its own tools and assesses every prosecution finding against the evidence.
4. `clear.contracts` validates every report, debate turn and assessment against a schema, and checks that each one cites exact, valid evidence IDs. A rejected answer is asked again once.
5. The analyst reads the review on the case page or asks the assistant about it, and records the decision. The agents never decide.

## Quickstart

```powershell
# 1. Install dependencies with uv
uv sync --locked

# 2. Configure environment
# Copy .env.example to .env and insert your API key
copy .env.example .env      # Windows
# cp .env.example .env      # macOS and Linux

# 3. Run tests
uv run pytest
```

`uv run pytest` needs no internet, API key or database: the tests use a scripted model and
small example data, and skip MongoDB integration tests by default.

## Run the app

```bash
uv run streamlit run app/main.py
```

### Analyst sign-in

Set `MONGODB_URI` in the root `.env` and use an active account from `clear.users`.
The app verifies the password against the stored scrypt hash at sign-in. Account changes
take effect at the next sign-in. Changing a display name preserves the stable analyst label
used for decisions and dashboards.

All signed-in analysts have the same app features. Demo decisions affect the audit trail and dashboards,
and the demo account can make paid model calls.

**Forgot password?** opens an email draft to CLEAR support. After verifying the requester,
an operator can reset the password locally using the same `MONGODB_URI` as the app.

```powershell
uv run python -m scripts.manage_users reset demo
```

Replace `demo` with the target username. Enter the new password at the prompts and
deliver it privately. Never request the old password by email. For a new installation,
create the first account with the command below, replacing the example values.
Keep the label unique and stable. The script prompts for the password.

```powershell
uv run python -m scripts.manage_users create example --name "Example Analyst" --label Example
```

Run `uv run python -m scripts.manage_users --help` for the other account operations.

Use the initials menu to sign out and clear the session. Refreshing the page requires
a new login. This prototype allows unlimited attempts. Restrict access to trusted users
and add rate limiting before public deployment.

**AI disclosure.** The app tells analysts that they are using an AI system (EU AI Act,
Article 50). The Assistant page explains which data goes to the AI provider and to Langfuse, and
the chat stays disabled until the analyst agrees. The case page marks the review as
AI-generated: it can be wrong, it is not proof of wrongdoing, and the decision is the analyst's.

**Personal data.** CLEAR records the analyst's stable label on each
decision they save, needed to know who decided what. It is kept with the decision, which is
never edited or deleted, as an audit trail. The transactions are the synthetic IBM AML dataset.

## Evaluation

Install the project first using the [quickstart](#quickstart), and run every command from the
repository root. Without `--live` a command makes no model calls and costs nothing. With
`--live` it calls the model in `.env` and uses API credit.

**Chat assistant** ([criteria](clear/evaluation/chat_evaluation_criteria.md)). 18 cases in
[chat_cases.json](clear/evaluation/chat_cases.json). The script checks which tools the assistant
called and with which arguments. The answers are scored by hand in Langfuse.

```bash
uv run python -m clear.evaluation.run_chat_evaluation                         # checks the cases file, free
uv run python -m clear.evaluation.run_chat_evaluation --live                  # runs every case, paid
uv run python -m clear.evaluation.run_chat_evaluation --live --group ordinary  # one group
uv run python -m clear.evaluation.run_chat_evaluation --live --cases ordinary-01
```

The chat uses `CHAT_MODEL`. It reads transactions from the app's store but writes decisions only
to a temporary file, and `review_alert` returns the demo review, so no real debate starts.
Results go to `clear/evaluation/results/chat-<date>/` (`report.md` and `details.json`).

**Mediator** ([criteria](clear/evaluation/evaluation_criteria.md)). 10 fictional cases with
known answers, some with planted errors. The debate is scripted and only the mediator uses the
model. The script prints PASS or MISS per finding.

```bash
uv run python -m clear.evaluation.run_mediator_probe          # checks the scripted debates, free
uv run python -m clear.evaluation.run_mediator_probe --live   # the real mediator, paid
```

**One full review** of a saved test alert, with tracing:

```bash
uv run python scripts/run_agent_review.py --list-alerts
uv run python scripts/run_agent_review.py --row-id 123456     # paid
```

**Regulation retrieval**, a local benchmark with no model calls:
`uv run python -m clear.evaluation.evaluate_regulation_retrieval`.

Re-run the chat and mediator sets after every prompt or model change.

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

The counting is in `app/dashboard_data.py` (tested in `app/tests/`), the charts in
`app/dashboard_charts.py`. Decision colours follow the review statuses (Escalated red,
In review violet, Closed green), stacked with violet between red and green so that
red-green colour-blind readers can tell them apart.

## Where the data lives

| What | Where | In git |
|---|---|---|
| Transactions (the model's subsample, 750,045 transfers, 1â€“10 Sep 2022) | MongoDB Atlas, `clear.transactions`; or the local files `modelling/data/processed/sample/group/*.parquet` | No |
| Analyst accounts and password hashes | MongoDB Atlas, `clear.users` | No |
| Analyst decisions | MongoDB Atlas, `clear.analyst_decisions`, or SQLite for offline tests | No |
| Completed agent reviews | MongoDB Atlas, `clear.reviews`; or the same local SQLite file | No |
| What the model needs to score an alert's day, and the list of alerts | `modelling/runtime_data/` (meta, features and `alerts.parquet`, without labels) and `modelling/models/txn_scorer.joblib` | Yes |
| Regulation corpus | `clear/legislations/` | Yes |

`clear/store.py` is the only code that reads or writes transactions, decisions and reviews.
`make_store()` returns a `MongoStore` when `MONGODB_URI` is set and a `ParquetStore` (local
Parquet files read with DuckDB, plus SQLite) when it is not. Both implement the same interface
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

**Without MongoDB**, you can run offline tests and open the landing page. Sign-in
requires MongoDB even when local transaction files are available.

### Set up MongoDB Atlas

1. In Atlas, open **Database & Network Access**. For a new installation, grant
   `readWrite` on `clear` and allow the required client addresses under **Network Access**.
   The shared prototype currently uses `readWriteAnyDatabase`, which also allows changes
   outside `clear`. The app and management script share the same database identity, so
   database logs alone cannot distinguish their actions.
2. Set `MONGODB_URI` in the root `.env` using the connection string from **Connect > Drivers**.
   Atlas enforces access through roles. A database name in the URL only selects a default.
3. Load the transactions once from a computer with the [preprocessed data](#rebuild-local-data).

   ```bash
   uv run python scripts/load_transactions.py --dry-run   # builds the documents, sends nothing
   uv run python scripts/load_transactions.py             # loads into an empty collection
   uv run python scripts/load_transactions.py --replace   # drops the transactions and reloads
   ```

   It loads in batches of 10,000, retries a dropped connection, checks the final count,
   creates the indexes and prints the storage used (about 133 MB of 512 MB). It never touches
   the analyst decisions.
4. Optional integration tests drop collections in `clear_test`. In a separate shell,
   point `MONGODB_URI` at a disposable test instance with access to `clear_test`,
   set `$env:RUN_MONGO_TESTS = "1"` and run `uv run pytest clear/tests/test_store_mongo.py -v`.
   Never run these tests with the shared project credential.

After the preprocessing or the model changes, run
`uv run python scripts/export_runtime_data.py` to refresh `modelling/runtime_data/`, then commit it.

### Rebuild local data

Keep the IBM HI-Small transactions, accounts and patterns files in `modelling/data/raw/`.
If you already have an ignored local `data` folder under the previous modelling directory,
move it to `modelling/data/` before running the pipeline. Leave the root `data/` folder in place.
Review the [EDA](modelling/pipeline/01_EDA.ipynb) for the sampling and feature definitions.

```powershell
uv run --locked python modelling/src/join_sql.py
uv run --locked python modelling/src/verify_join.py
uv run --locked --with matplotlib==3.11.2 python modelling/pipeline/02_PREPROCESSING.py
```

Retraining is optional. Running `uv run --locked --with matplotlib==3.11.2 python modelling/pipeline/03_MODELLING.py`
replaces saved models, predictions and reports. Refresh runtime data after retraining.

## Deploy it

The public deployment runs at <https://capstone-project-y99to5s9agxejzvjecqcsy.streamlit.app>.

For an existing deployment, check the configured entry point when moving to this layout.
The Streamlit entry point is now `app/main.py`.

Streamlit Community Cloud runs the app from this GitHub repository, free.

1. At <https://share.streamlit.io>, sign in with GitHub and click **Create app**: this
   repository, its branch, and the main file `app/main.py`.
2. In **Advanced settings**, choose Python 3.12 (as in `.python-version`) and paste the secrets
   into **Secrets** as TOML:

   ```toml
   PROVIDER = "anthropic"
   ANTHROPIC_API_KEY = "..."
   MONGODB_URI = "mongodb+srv://..."
   LANGFUSE_PUBLIC_KEY = "pk-lf-..."
   LANGFUSE_SECRET_KEY = "sk-lf-..."
   TRACE_CONTENT = "true"
   ```

   The public deployment uses `TRACE_CONTENT = "true"`: prompts and answers are recorded in
   Langfuse for 30 days, which is acceptable because the data is synthetic. Set it to `"false"`
   for real customer data (see [docs/TRACING.md](docs/TRACING.md)).

   The prototype shares one credential for the app and account management. Anyone
   with that credential can modify accounts and data in `clear`. Keep it private.
   Separate these privileges before using the app in production.
3. In Atlas **Network Access**, allow only the network addresses required by the deployment.
4. **Deploy.** Community Cloud installs the exact versions in `uv.lock`; the logs are under
   **Manage app**.

What to know:

- The server's disk is reset on every deploy and reboot, and `modelling/data/` is not in git. That is
  why transactions, decisions and reviews live in Atlas: without `MONGODB_URI`, sign-in is unavailable.
- An app nobody opens for twelve hours goes to sleep. Open it before a demonstration.
- `packages.txt` lists the system packages Community Cloud installs before the app starts:
  `libgomp1`, the OpenMP library LightGBM needs on Linux.
- `app/main.py` puts the repository root on the import path, so `clear` is found
  whether or not Community Cloud installs the project itself.

## Credits

The storage layer follows the course's reference project
[mb-cardoso/expense-agent](https://github.com/mb-cardoso/expense-agent): a `Store` protocol
with a local and a MongoDB implementation chosen by `make_store()`, `config.py` as the only
module that reads the environment, one store per browser tab, and a MongoDB test that runs in
its own database on explicit opt-in. The code in `clear/store.py` and
`scripts/` was written for CLEAR.

`.devcontainer/devcontainer.json` is the dev container template that GitHub Codespaces and
Streamlit Community Cloud generate. No other code is taken from another project.

Data and sources:

- Transactions: the synthetic IBM *Transactions for Anti Money Laundering* dataset (HI-Small),
  from Kaggle (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`), described in
  Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*,
  NeurIPS 2023. `modelling/pipeline/03_MODELLING.py` compares the model with the F1 scores
  published there.
- Legal texts in `clear/legislations/`: EU legislation from EUR-Lex and guidelines from the
  European Banking Authority. Each source and its address are listed in
  `clear/regulation_retriever.py`.
