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
| [clear](clear/README.md) | Agents, tools, prompts, storage and tests |
| [clear/evaluation](clear/evaluation/) | Evaluation sets and results |
| [modelling](modelling/) | Data preparation and the scoring model |
| [scripts](scripts/) | Data loading, user accounts and single reviews |
| [docs](docs/) | [Architecture](docs/ARCHITECTURE.md), [tools](docs/TOOLS.md), [tracing](docs/TRACING.md), [operations](docs/OPERATIONS.md) |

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

Add your API key to `.env`. The tests need no API key, internet or database. Signing in to the app
needs `MONGODB_URI` in `.env` and an analyst account (see [operations](docs/OPERATIONS.md)).

## Evaluation

Without `--live` these commands are free. With `--live` they call the model and use API credit.

```bash
uv run python -m clear.evaluation.run_chat_evaluation --live     # assistant, 18 cases
uv run python -m clear.evaluation.run_mediator_probe --live      # mediator, 10 cases
uv run python scripts/run_agent_review.py --row-id 3519372       # one full review (paid)
uv run python -m clear.evaluation.evaluate_regulation_retrieval  # regulation search, free
```

Criteria and results: [assistant](clear/evaluation/chat_evaluation_criteria.md),
[agents and mediator](clear/evaluation/evaluation_criteria.md).

## Deployment

The app runs on Streamlit Community Cloud from this repository, with `app/main.py` as entry
point. Keys go in the app's Secrets, never in git. Steps are in [operations](docs/OPERATIONS.md).

## AI and personal data

The app tells users they are using an AI system (EU AI Act, Article 50). The chat stays off until
the analyst accepts the data notice, and every review is marked as AI-generated and not proof.
Personal data is limited to analyst accounts and the analyst's label on each
decision. Traces, with prompts and answers, are kept in Langfuse
for 30 days ([tracing](docs/TRACING.md)). The transactions are synthetic.

## Credits

The storage layer follows the course's reference project
[mb-cardoso/expense-agent](https://github.com/mb-cardoso/expense-agent): a `Store` protocol with
local and MongoDB implementations, and `config.py` as the only module that reads the
environment. No other code is taken from another project.

The data is the synthetic IBM *Transactions for Anti Money Laundering* dataset (HI-Small, Kaggle),
from Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering
Models*, NeurIPS 2023. The legal texts come from EUR-Lex and the European Banking Authority; their
sources are listed in `clear/regulation_retriever.py`.
