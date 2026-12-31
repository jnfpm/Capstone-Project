# CLEAR - Collaborative Laundering Evidence & Alert Review

CLEAR helps AML (anti-money laundering) analysts review alerts. A machine learning model flags
suspicious transactions. For each alert, a Prosecution agent and a Defense agent investigate and
debate the case, and a Mediator agent checks every claim against the evidence. An assistant
answers questions in a chat. The analyst always makes the decision.

**Live app:** <https://capstone-project-y99to5s9agxejzvjecqcsy.streamlit.app>

## How it works

1. A LightGBM model scores each day's transactions and flags alerts (`modelling/`).
2. For one alert, `clear/service.py` builds the case: the transfer, its history and the model's reasons.
3. `clear/orchestrator.py` runs the review. Prosecution and Defense investigate with their own
   tools and write independent reports, then debate in up to two rounds. The Mediator checks the
   debate with its own tools and assesses each finding.
4. Every answer comes back as structured output and must cite existing evidence (`clear/contracts.py`).
5. The analyst reads the review, asks the assistant (`clear/agents/chat_agent.py`) and records a decision.

| Folder | Contents |
| --- | --- |
| [app](app/) | Streamlit interface |
| [clear](clear/) | Agents, tools, prompts, storage and tests |
| [clear/evaluation](clear/evaluation/) | Evaluation sets and results |
| [clear/reference_cases](clear/reference_cases/) | Five fictional cases used for development and tests |
| [modelling](modelling/) | Data preparation and the scoring model |
| [scripts](scripts/) | Data loading, user accounts and single reviews |
| [docs](docs/) | [Architecture](docs/ARCHITECTURE.md), [tools](docs/TOOLS.md), [tracing](docs/TRACING.md), [operations](docs/OPERATIONS.md) |

| Module in `clear/` | Job |
| --- | --- |
| `config.py` | Provider, model, keys and response budget, read from `.env` |
| `contracts.py` | Data shapes, JSON schemas and validation |
| `case_data.py` | Chooses the transfers the agents see: the alert, the 48 hours before it and, on request, five more days |
| `case_context.py` | Turns the alert, its history and the model output into evidence with stable IDs |
| `prompts.py` | Every instruction sent to a model |
| `llm.py` | Model calls, parsing and validation |
| `agents/` | Assistant (`chat_agent.py`), Prosecution, Defense and Mediator |
| `tools/` | Assistant tools, investigation tools and mediator tools |
| `orchestrator.py` | Runs the reports, the debate and the Mediator in order |
| `service.py` | Scores an alert's day and hands the case to the agents |
| `decisions.py` | Checks each analyst decision before it is saved |
| `store.py` | Reads transactions and saves decisions and reviews |
| `regulation_retriever.py` | Searches the local legal texts |
| `tracing.py` | Sends each request's trace to Langfuse |

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

macOS and Linux:

```bash
uv sync --locked
cp .env.example .env
uv run pytest
uv run streamlit run app/main.py
```

Windows (PowerShell):

```powershell
uv sync --locked
copy .env.example .env
uv run pytest
uv run streamlit run app/main.py
```

Add your API key to `.env`. The tests need no API key, internet or database: they use a
scripted model and small example files. Signing in to the app needs `MONGODB_URI` in `.env` and
an analyst account (see [operations](docs/OPERATIONS.md)).

The reviews were evaluated with this configuration in `.env`. Without `MODEL`, Anthropic falls
back to `claude-haiku-5-5`, and the assistant uses `CHAT_MODEL` (default `claude-sonnet-5-5`).
Restart the app after changing `.env`.

```dotenv
PROVIDER=anthropic
MODEL=claude-opus-5-5
ANTHROPIC_MAX_TOKENS=8192
```

Opus was chosen after earlier tests: with the same prompts, Haiku reports still had factual
errors and Sonnet reports left out points, while two Opus sets met the criteria. The 8,192 tokens
are a maximum per call, and an answer cut at that limit is rejected.

## The review

**Investigation.** Prosecution and Defense each start from the alert and choose which
[investigation tools](docs/TOOLS.md#investigation-tools) to call, up to 6 model calls each. Each
has its own conversation and can cite only facts it received. Neither sees the other's report.
Each then writes a draft and edits it once against the same evidence, and both are validated. After
both reports, all the evidence they found is combined by ID, and the debate and the Mediator
use that combined case.

**Debate.** Defense replies to the Prosecution findings it chooses (agree, qualify or disagree).
Prosecution always rebuts (maintain, revise or withdraw). Defense then answers, in one call, only
the points still open:

| Prosecution | Defense agreed | Defense qualified or disagreed |
|---|---|---|
| Maintain | Closed | Defense answers |
| Revise | Defense answers | Defense answers |
| Withdraw | Closed | Closed |

Every reply names its finding, a position, a short claim and its evidence, and a turn can answer
each finding once. Silence is never agreement. A skipped point does not stop the debate (the
Mediator is told which points had no reply), but an unknown finding or evidence ID that is
still wrong on the second attempt does. The debate ends as `no_pending_objections` (nothing
left to answer), `max_rounds_reached` (Defense gave its final answer) or `error` (the valid turns
are kept and the Mediator does not run).

**Mediator.** It first checks the debate with its own [tools](docs/TOOLS.md#mediator-tools),
up to 6 lookups chosen by the model, then assesses every original Prosecution finding, including
withdrawn and undiscussed ones, using only the original evidence. `supported` and
`partially_supported` mean the evidence backs all or part of the claim. `not_supported` means
the evidence contradicts it, which does not prove the opposite. `inconclusive` means the
evidence is missing or conflicting, and must come with an open question. For a recommendation
such as "further review is warranted", it rates only the facts behind it. The `Debate:` line
under each finding is written by the code (`debate_record`), so it cannot misreport the debate.
The answer has one required key per finding (`finding_1` to `finding_N`), so no finding can be
left out. Open questions for the whole case appear once, and the summary has two to four
sentences, no new facts and no recommendation to file or close. It never decides guilt or
innocence.

**Retries.** A rejected or failed debate turn or Mediator answer is asked once more. A report
that fails validation stops the review. The Mediator's second attempt is told why its first
answer was rejected (for example "missing: 2, 3") and reuses its checks. If the Mediator fails
twice, the analyst still gets the debate. Each attempt is a separate step in the trace. A review
makes up to 30 model calls, and a saved review makes none.

**Evidence IDs.** In prompts, evidence is labelled `E1`, `E2`… to save tokens. The code turns the
labels back into the real IDs and rejects unknown ones. A valid ID proves that a fact exists,
not that it supports the claim.

## Case data and legal texts

`service.py` loads the alert's day from `modelling/runtime_data/` (label-free copies of the
preprocessed files), applies the model's daily alert rule and builds the case. `case_data.py`
takes the history from the store: the alert and up to 20 transfers from the 48 hours before it
that involve either account, plus up to 20 older ones on request. Every history has a coverage
note saying that it is complete only for the sampled accounts and whether it was cut. When the
data is missing, the review says so instead of treating it as an empty history. Use the
scikit-learn version that trained the saved model, and compare a day's scores with
`modelling/pipeline/03_MODELLING.py` after changing it.

`regulation_retriever.py` searches the EU texts in `clear/legislations/` with BM25 ranking and
a small AML topic map, using the alert's fields as search terms. Texts dated after the case, such
as the AMLR (Regulation 2024/1624, applying from 10 July 2027), are left out and listed in the
coverage note. Each passage carries its title, article, version and official address. The search
does not decide whether a law applies, and directives still need national transposition. To download
the texts again:

```bash
uv run python -m clear.regulation_retriever --download
```

## Use it from code

```python
from clear.service import review_alert
from clear.store import make_store

result = review_alert(681848, store=make_store())          # full review, up to 30 calls
reports = review_alert(681848, store=make_store(), mediate=False)  # two reports only, up to 16
print(result.debate.prosecution, result.debate.stop_reason, result.mediation)
```

The same from the terminal, without saving the result:

```bash
uv run python scripts/run_agent_review.py --row-id 681848
uv run python scripts/run_agent_review.py --row-id 681848 --no-mediate
```

To see a full review with no model calls, run the prewritten demo or its test:

```bash
uv run python -m clear.reference_cases.show_simulated_debate
uv run python -m pytest clear/tests/test_reference_case_debate.py clear/tests/test_debate.py -v
```

`clear/reference_cases/run_agent_iteration.py <new_name>` runs the fictional cases with the model
and saves one file per case, never overwriting old results (up to 16 calls per case).

## Evaluation

Without `--live` these commands are free. With `--live` they call the model and use API credit.

```bash
uv run python -m clear.evaluation.run_chat_evaluation --live     # assistant, 18 cases
uv run python -m clear.evaluation.run_mediator_probe --live      # mediator, 10 cases
uv run python -m clear.evaluation.run_mediator_new_cases --live  # mediator, cases 11 to 13
uv run python scripts/run_agent_review.py --row-id 3519372       # one full review (paid)
uv run python -m clear.evaluation.evaluate_regulation_retrieval  # regulation search, free
```

The criteria and results of every agent are in
[CRITERIAEVALUATION.md](clear/evaluation/CRITERIAEVALUATION.md). The scoring model's results (PR-AUC,
precision and recall for each daily alert budget) are in
[model_findings.md](modelling/reports/model_findings.md). The regulation benchmark reports
Hit@5 and MRR@5 for six queries. It checks for regressions and is not a validated legal
benchmark.

## Deployment

The app runs on Streamlit Community Cloud from this repository, with `app/main.py` as entry
point. Keys go in the app's Secrets, never in git. Steps are in [operations](docs/OPERATIONS.md).

## AI and personal data

The app tells users they are using an AI system (EU AI Act, Article 50). The chat stays off until
the analyst accepts the data notice, and every review is marked as AI-generated and not proof.
Personal data is limited to analyst accounts and the analyst's label on each decision. Traces,
with prompts and answers, are kept in Langfuse for 30 days ([tracing](docs/TRACING.md)). The
transactions are synthetic.

## Credits

The storage layer follows the course's reference project
[mb-cardoso/expense-agent](https://github.com/mb-cardoso/expense-agent): a `Store` protocol with
local and MongoDB implementations, and the settings read from `.env` in `config.py`. No other
code is taken from another project.

The data is the synthetic IBM *Transactions for Anti Money Laundering* dataset (HI-Small, Kaggle),
from Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering
Models*, NeurIPS 2023. The legal texts come from EUR-Lex and the European Banking Authority, and
their sources are listed in `clear/regulation_retriever.py`.
