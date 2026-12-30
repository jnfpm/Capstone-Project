# CLEAR architecture

CLEAR helps an anti-money laundering (AML) analyst decide which transfers to investigate.
It works with the synthetic IBM HI-Small dataset. A LightGBM model ranks transfers for
each day. An analyst can then open an alert, inspect the evidence and request a review
from the AI agents. The analyst decides whether to escalate the case, request more
information or close it.

Three records describe different aspects of the same transaction. The **alert** records
the model's selection. The **review** records what the agents found. The **decision**
records the analyst's judgement. They share a transaction identifier (`row_id`), so an
analyst can revisit the evidence even after a decision changes.

## 1. System overview

Training takes place before deployment. Streamlit serves the application from the
repository, while MongoDB Atlas holds the transaction history and the records that
must survive a redeployment. The diagram follows the main data flows. An analyst can
open a case and record a decision without requesting a language model review.

```mermaid
flowchart TB
    subgraph Offline["Data preparation and training"]
        Raw["IBM HI-Small"] --> Sample["Join and sample accounts"]
        Sample --> Training["Build features and train LightGBM"]
        Training --> Files["Saved model, predictions and runtime data"]
    end

    subgraph App["Streamlit application"]
        Login["Sign in"] --> Queue["Alerts and dashboards"]
        Login --> Chat["Assistant"]
        Queue --> Case["Case page"]
    end

    subgraph Logic["Case analysis"]
        Tools["Assistant tools"] --> Service["Case service"]
        Service --> Search["Regulatory search"]
        Service --> Review["Investigation, debate and mediation"]
        Review --> Result["Review for the analyst"]
    end

    Sample -->|Transaction loader| DB[("Atlas transactions")]
    Users[("Atlas users")] -->|Account| Login
    DB -->|Transfer history| Service
    Files --> Queue
    Files --> Tools
    Files --> Service
    Chat --> Tools
    Case --> Service
    Case -->|Analyst decision| Records[("Atlas decisions and reviews")]
    Tools -->|Analyst decision| Records
    Result -->|Completed reviews| Records
    Docs["Local legal texts"] --> Search
```

The three Atlas symbols represent collections in the same MongoDB database.
The Assistant and the investigation agents use an external language model provider.
When tracing is enabled, Langfuse records the steps within each request. These services
are shared across the application and are described in [Section 8](#8-configuration-and-tracing).

### Responsibilities in the repository

| Component | Main modules | Responsibility |
|---|---|---|
| Interface | `app/main.py`, `app/pages/`, `app/about_views.py` | Handle navigation, collect analyst input and display results. |
| Identity | `app/auth.py`, `app/credentials.py` | Verify credentials and establish the analyst's identity for the session. |
| Case preparation | `clear/service.py`, `clear/case_data.py`, `clear/case_context.py` | Reproduce an alert and assemble the evidence available for investigation. |
| Application rules | `clear/orchestrator.py`, `clear/decisions.py` | Control the review sequence and validate analyst decisions. |
| Agents | `clear/agents/` | Handle the conversation and the three roles in a case review. |
| Tools | `clear/tools/` | Define which operations each agent can request. |
| Model access | `clear/llm.py`, `clear/agents/chat_agent.py` | Send structured generation requests and run conversations with tool calls, respectively. |
| Prompts and validation | `clear/prompts.py`, `clear/contracts.py` | Define instructions, response formats and checks on the evidence cited. |
| Legal sources | `clear/regulation_retriever.py`, `clear/legislations/` | Find passages in the local collection and report search coverage. |
| Persistence | `clear/store.py` | Provide the same transaction, decision and review operations for both storage backends. |
| Configuration and monitoring | `clear/config.py`, `clear/tracing.py` | Read environment settings and record request traces. |
| Machine learning | `modelling/pipeline/`, `modelling/src/` | Prepare data, train the transaction model and reproduce its scores. |
| Operational scripts | `scripts/` | Export runtime data, load transactions, manage accounts and run individual reviews. |

The separation lets the case page and the Assistant use the same review logic.
For example, changing the rules for accepting a decision in `clear/decisions.py`
affects both entry points. Neither page needs to build a model prompt or interpret
a debate response.

## 2. From source data to alerts

### Preparing the sample

`modelling/src/join_sql.py` uses DuckDB to join transfers to account information.
The [exploratory notebook](../modelling/pipeline/01_EDA.ipynb) examines the full
dataset and the sample used for modelling.

`subsample_split.py` selects accounts, called *seeds*, and keeps their incoming and
outgoing transfers over the study period. Sampling individual transfers would leave
gaps in the activity used to calculate account behaviour. The sample also retains
all transfers labelled as laundering. Each row has a weight to estimate the volume
it represents in the original population.

This design has two limitations. A counterparty outside the seed accounts can have
an incomplete history. Also, sampling uses labels across the study period, so later
activity can influence which accounts enter the training sample. This matters when
interpreting the results as an estimate of performance on future traffic.

### Training and selecting alerts

1. The sampling script produces two assignments of the same transfers. The time
   split separates periods. The group split keeps related schemes together.
2. [Preprocessing](../modelling/pipeline/02_PREPROCESSING.py) builds features for
   sampled transfers, using the full joined history by default. It writes feature
   tables and the metadata needed to identify each row and its split.
3. [Modelling](../modelling/pipeline/03_MODELLING.py) uses temporal validation to
   choose training settings. It evaluates the models on held-out transactions and
   saves the fitted models, predictions and metrics.

The main LightGBM model achieved the highest precision-recall area among the
variants in the [model report](../modelling/reports/model_findings.md). This metric
measures how well the ranking concentrates rare positive cases near the top.

The daily review budget is **0.50% of weighted transaction volume**. For each day,
the scoring code ranks eligible transfers and finds the score where cumulative
weight reaches the budget. All transfers tied at the cutoff qualify. The number of
alerts can therefore vary from day to day. The risk bands displayed in the app
describe alerts after selection.

### Files used by the application

| File under `modelling/` | Consumer and purpose |
|---|---|
| `models/txn_scorer.joblib` | The case service loads the fitted model and its scoring settings. |
| `models/test_scores.parquet` | The Alerts page reads selected columns for the queue. The Transactions dashboard also reads unflagged test rows. |
| `runtime_data/alerts.parquet` | The Assistant lists flagged test transfers using their identifiers, timestamps and scores. |
| `runtime_data/*_meta.parquet` | The service locates transactions and determines daily eligibility and weights. The dashboard joins test metadata by `row_id`. |
| `runtime_data/*_features.parquet` | The service reads the input columns required by the fitted model. |

[The export script](../scripts/export_runtime_data.py) derives the Assistant's alert
list from the same main-model flags used by the Alerts page. It also exports features
and metadata for train, validation and test so that the service can locate cases
across splits. The deployed application does not need the full training dataset.

After retraining, regenerate the exports from the matching preprocessing and model
outputs. Publish them together with the fitted model and test scores. If transaction
identifiers change, check the Atlas data and existing case records before deployment.
A saved review is retrieved by `row_id`, so reusing an identifier for a different
transfer would associate it with the wrong evidence.

## 3. Analyst session and application pages

`app/main.py` shows the landing page and sign-in form before granting access to the
workspace. At sign-in, `app/auth.py` looks up the account in `clear.users`, checks
that it is active and verifies the password against a salted scrypt hash. A database
connection failure is retried once. If authentication is unavailable, the workspace
remains closed.

Streamlit keeps the username, display name and stable analyst label in the session.
The label preserves attribution when a display name changes. The app creates a store
and a set of Assistant tools for that session. Signing out clears the session,
including the selected alert, consent and conversation history.

- **Alerts** combines saved model flags with the latest decision for each transfer.
  Opening an alert takes the analyst to its case page.
- **Case** presents the score explanation, transaction history and legal references.
  The analyst can request an AI review or record a decision directly.
- **Assistant** accepts follow-up questions and can act on a selected alert.
- **Dashboards** separates analyst activity from transaction volume. Activity counts
  decision events, including earlier decisions on the same alert. The Transactions
  dashboard counts rows in the test sample, whereas the model report also estimates
  population volumes using weights.
- **About** contains the user guide, AML Knowledge Hub and feedback form.

## 4. Conversational Assistant

The Assistant chooses its next action from the tools registered for the session.
For example, an analyst might ask which alerts have the highest scores and then ask
whether the first one has already been reviewed. The Assistant can list alerts,
identify the transfer from the previous exchange and call `get_review` to look for
an existing assessment. Reading a saved assessment incurs no new investigation calls.

`app/pages/assistant.py` passes the conversation to `run_chat_turn`. The session
retains previous messages and a short log of tool outcomes so that the model can
refer to actions it has already taken. Selecting a different alert starts a new
conversation with a new identifier.

`clear/agents/chat_agent.py` sends the available tool definitions to the provider.
When the model requests a tool, the application checks its name and arguments,
executes the registered function and returns the result to the model. A turn
allows five rounds of tool use followed by a final response without tools. This
bounds the work a single question can trigger in the conversation loop.

The Assistant can request a full investigation through `review_alert`. Once that
request starts, the orchestrator controls the order of the review. The analyst can
also start the same process from the case page. [TOOLS.md](TOOLS.md) describes the
arguments, results and failure conditions for each tool.

## 5. How a case is investigated

### Preparing the evidence

When building a case, `clear/service.py` locates the transfer in the split metadata.
It loads eligible transfers for the same day and aligns the feature rows by `row_id`.
A score alone cannot establish whether a transfer reached that day's cutoff. The
service therefore scores the day, verifies that the transfer qualified and computes
the more expensive explanation only for the selected transfer.

The case service passes an explicit list of fields to the agents. Ground-truth labels
and scheme identifiers used in evaluation are excluded. The score explains why the
transfer entered the queue. It cannot establish that laundering occurred.

`clear/case_data.py` retrieves the transfer and up to 20 recent transfers involving
either account in the preceding 48 hours. An agent can request the previous five
days separately. The coverage note records the window and any limits on the results.
A missing history file and a search that returned no transfers have different
meanings, which the service preserves in the case context.

### Finding regulatory evidence

The initial search uses case details such as payment formats and countries, together
with the model's reasons for flagging the transfer. Agents can request further
searches during the investigation.

`clear/regulation_retriever.py` divides locally stored legal texts into passages.
It uses BM25 to rank passages by the query terms and gives extra weight to shared
topics. Local search lets analysts inspect the source of a quotation without a live
web request. It can miss relevant passages that use different terminology.

For a dated case, the retriever checks the source version against the transaction
date. For regulations it also checks the general application date. It excludes
sources that fail these checks and reports the scope of the search. A retrieved
passage still requires interpretation in the relevant jurisdiction.

### Independent reports, debate and mediation

```mermaid
flowchart TD
    Alert["Flagged transfer"] --> P["Prosecution investigation"]
    Alert --> D["Defense investigation"]
    P --> PR["Prosecution report"]
    D --> DR["Defense report"]
    PR --> Reply["Defense replies to the findings"]
    DR --> Reply
    Reply --> Rebuttal["Prosecution responds"]
    Rebuttal --> Pending{"Objections still open?"}
    Pending -->|Yes| Final["Final Defense response"]
    Pending -->|No| M["Mediator checks the evidence"]
    Final --> M
    M --> Assessment["Assessment and open questions"]
```

The two branches represent independent access to evidence. The orchestrator runs
them in sequence, withholding the first report from the second investigator.

1. **Independent investigations.** Prosecution looks for grounds for suspicion.
   Defense considers alternative explanations. Each starts with the alert and uses
   its own read-only tools in `clear/tools/investigation_tools.py`. Each side drafts
   and revises a report. Its citations must refer to evidence that it actually saw.
2. **Debate.** Once both reports pass validation, `clear/orchestrator.py` combines
   the evidence. Defense replies to the findings and Prosecution responds to the
   objections. If objections remain, Defense has one final opportunity to respond.
   This stopping rule limits cost while allowing a disputed point to be answered.
3. **Mediation.** The Mediator assesses each finding and records unresolved questions.
   Its [tools](../clear/tools/mediator_tools.py) can compare transfers, check the
   order of events and retrieve the original evidence behind a claim. This lets
   the Mediator check an assertion even when both sides agree on it.

The review ends with an assessment. Only a separate analyst action changes the
status of the alert.

### Model access and validation

`clear/prompts.py` defines the instructions for each role. `clear/llm.py` handles
report generation, debate responses and mediation. The Assistant and the agents'
investigations share the provider-specific tool loop in `clear/agents/chat_agent.py`.
Each role receives only the tools available to it.

`clear/contracts.py` defines the expected fields and validates relationships between
responses. For example, a reply must address the expected findings and its citations
must resolve to available evidence. The Anthropic generation path supplies a JSON
Schema to the provider. The Google path requests JSON. Both paths parse and check
the returned data in Python. A valid citation establishes that the referenced
evidence exists. The analyst must still judge whether it supports the claim.

### Review cost and recovery

A new review can involve up to **30 model calls** under the current application
limits. The calculation excludes the surrounding Assistant conversation and any
network retries made internally by a provider SDK.

| Stage | Maximum calls | Calculation |
|---|---:|---|
| Independent investigations | 12 | Two tool loops with up to six model calls each |
| Reports | 4 | One draft and one revision for each side |
| Debate | 6 | Up to three turns with two attempts each |
| Mediator investigation | 6 | One tool loop, reused if the assessment needs a second attempt |
| Mediator assessment | 2 | One initial attempt and one retry |

An investigation can stop looking up evidence early, and a debate can end before
the final Defense response. A tool lookup and a model call are distinct operations.
One model response can request several lookups.

If an initial report fails validation, the investigation cannot proceed to debate.
A failed debate turn or assessment gets a second attempt. If the Mediator's own
lookups stop early, it can still assess the available evidence and the trace records
a warning. If a debate turn or assessment ultimately fails, the application returns
the validated material with the failed stage and marks the review incomplete.

## 6. Storage and persistence

### Choosing a backend

Streamlit Community Cloud runs the application from the repository. Local writes
cannot be relied on to survive a redeployment. Atlas keeps the transaction sample
and analyst records available across sessions. The fitted model and runtime files
change only when the modelling pipeline is rerun, so they travel with the code.

`make_store()` in `clear/store.py` selects an implementation of the `Store` protocol.

| Backend | Transaction source | Decisions and reviews |
|---|---|---|
| `MongoStore` | MongoDB Atlas, database `clear` | Documents in `analyst_decisions` and `reviews` |
| `ParquetStore` | DuckDB queries over `modelling/data/processed/sample/group/` | SQLite at `DECISIONS_DB_PATH` |

With no `MONGODB_URI`, local scripts and tests can use the second backend when
the source files are available. Signing in to Streamlit still requires MongoDB.
The two implementations use the same ordering for transfers with equal timestamps,
so limiting a history query produces comparable evidence.

### Collections and access patterns

- `users` holds accounts managed by [manage_users.py](../scripts/manage_users.py).
  Account administration and the app share `MONGODB_URI`. Anyone with that database
  credential has the permissions assigned to it, including any account-management
  permissions. Signing in as an analyst does not restrict direct database access.
- `transactions` holds one document per sampled transfer. [The loader](../scripts/load_transactions.py)
  copies only the fields listed in `store.MONGO_FIELDS`, excluding labels and sampling
  information. The application reads this collection. Indexes on each account and
  timestamp support history searches in either direction.
- `analyst_decisions` and `reviews` retain earlier entries. Each uses a sequence
  number from `counters` so records written in the same second have a definite order.
  An index on `row_id` and descending sequence supports retrieval of the latest entry.

### Decisions and saved reviews

`clear/decisions.py` validates the decision, note length and analyst label before
appending a UTC timestamped record. The Assistant's decision tool takes the identity
from the session. If a decision already exists, the tool returns
`confirmation_required` unless the call explicitly confirms the change. The latest
entry determines the queue status. The activity dashboard retains the full history.

The case page and the Assistant check for a saved review before starting a new one.
A complete review requires a successful debate ending (`no_pending_objections` or
`max_rounds_reached`) and a Mediator assessment. The saved document contains the
reports, debate turns, cited evidence and assessment, together with the time,
provider and model.

Reusing a completed review avoids repeating the investigation across sessions.
Changing the prompts or model does not refresh an existing assessment. An incomplete
review is never saved. If a complete review cannot be written, the analyst can
still read it and sees a warning that it was not stored.

## 7. Failures and evaluation

### Handling failed requests

The tool dispatcher returns an error result for an unknown tool, invalid arguments
or a handled execution failure. The Assistant can explain the problem or request
different information. `MongoStore` allows five seconds for server selection. The
driver can retry eligible database operations after a network failure. The
[tool reference](TOOLS.md) documents retry behaviour in detail.

### Evaluating the model and the agents

Evaluation separates two questions. Did the model select useful alerts, and did
the agents interpret the available evidence correctly? A strong ranking does not
guarantee that a written investigation is well supported.

| Question | Where it is checked |
|---|---|
| Do the joins, sample and feature tables agree with their inputs? | `verify_join.py`, `verify_sample.py` and `verify_preprocessing.py` in `modelling/src/` |
| How does the daily budget affect precision and recall? | [Model report](../modelling/reports/model_findings.md) and [metrics](../modelling/models/metrics.json) |
| Do independent reports address the expected evidence? | `run_evaluation.py` and `score_evaluation.py` |
| How does the debate handle objections? | `run_debate_evaluation.py` prepares a debate for manual inspection in Langfuse. |
| Can the Mediator detect errors even when both sides agree? | `run_mediator_probe.py` uses fictional cases with deliberately introduced errors. |
| Does the Assistant choose the expected tools? | `run_chat_evaluation.py` isolates decisions in temporary storage and substitutes a simulated review. |
| Does the search return relevant legal passages? | `evaluate_regulation_retrieval.py` runs an offline retrieval benchmark. |

The agent and retrieval scripts are in [clear/evaluation](../clear/evaluation/).
[Reference cases](../clear/reference_cases/) provide controlled examples. The
[MongoDB integration tests](../clear/tests/test_store_mongo.py) use the separate
`clear_test` database and require explicit opt-in.

## 8. Configuration and tracing

[clear/config.py](../clear/config.py) reads environment settings and loads the
project-root `.env` for local use. [.env.example](../.env.example) lists the available
settings without credentials. `PROVIDER` selects the SDK. `MODEL` controls the
investigation agents, while `CHAT_MODEL` allows the conversational Assistant to use
a different model from the same provider.

When Langfuse credentials are configured, `clear/tracing.py` records a `chat-turn`
trace for each Assistant request. The conversation identifier links successive
turns. A review launched from the chat appears within that request. A review
started directly from the case page has its own `case-review` trace.

Model calls record timing and token usage. Tool spans capture the outcome of each
lookup or action. Handled failures appear as warnings so that a successful final
answer does not conceal an earlier problem.

The project's Langfuse Cloud EU policy is to keep traces for 30 days. Prompt and
response recording is enabled by default for the synthetic dataset.
`TRACE_CONTENT=false` hides inputs and outputs while retaining operational metadata.
A trace helps diagnose a request. The application retrieves the analyst's review
from the store independently of trace retention. [TRACING.md](TRACING.md) describes
the trace structure and how to inspect a failure.
