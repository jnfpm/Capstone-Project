# Tracing

CLEAR records every request in [Langfuse Cloud EU](https://cloud.langfuse.com) through its Python
SDK (`langfuse==5.3.0`). All Langfuse code is in `clear/tracing.py`, and the other modules use
its helpers.

## What a trace contains

Every analyst message produces one trace, linked to its conversation by a session ID. A
conversation starts when the app opens or the selected alert changes. Every step records its
timing, and every model call records the model, messages, response, tokens and stop reason.

```
chat-turn                          trace: question, answer, outcome, tools used
├─ chat-model-call                 the assistant chooses a tool
├─ review_alert                    tool: arguments, result
│  ├─ prosecution report
│  │  ├─ chat-model-call           the agent chooses a lookup (up to 6 calls)
│  │  ├─ get_transaction_history   one span per lookup (up to 8)
│  │  ├─ prosecution draft
│  │  │  └─ model-call
│  │  └─ prosecution revision
│  │     └─ model-call
│  ├─ defense report               same as prosecution
│  ├─ debate                       metadata: rounds_completed, stop_reason, failed_stage
│  │  ├─ defense_reply
│  │  │  └─ model-call
│  │  ├─ prosecution_rebuttal      metadata: pending finding numbers
│  │  │  └─ model-call
│  │  └─ defense_response          only when points are still open
│  │     └─ model-call
│  └─ mediator                     only after a successful debate; metadata: attempt
│     ├─ mediator investigation    its checks, made once
│     │  ├─ chat-model-call        the Mediator chooses a check (up to 6 lookups)
│     │  ├─ compare_transactions   transfers in time order, gaps, currencies
│     │  ├─ get_debate_point       one finding and every turn on it
│     │  └─ get_evidence           full text of evidence items
│     └─ model-call                the assessment
└─ chat-model-call                 the final answer
```

The tool spans appear only when the agent calls them, so they can repeat, come in any order or
be absent. A second attempt of a step is a second step with `attempt: 2`. The Mediator's second
attempt has no investigation, because it reuses the checks of the first.

Other entry points create their own trace with the same steps under it:

| Trace | Created by |
|---|---|
| `case-review` | A review started from the case page (`app/pages/case.py`) |
| `agent-review` | `scripts/run_agent_review.py` |
| `chat-evaluation-case` | `run_chat_evaluation.py`, one per case, in session `chat-eval-chat-<date>-<case>` |
| `evaluation-<case>` | `run_evaluation.py`, one per case, reports only |
| `debate-evaluation-<case>` | `run_debate_evaluation.py`, reports and debate, no Mediator |
| `mediator-eval-NN` | `run_mediator_probe.py`, one per case, Mediator only |

The trace is created in `run_chat_turn`, the assistant's model calls in `_run_anthropic_turn`
and `_run_google_turn`, and every tool call in `execute_tool`, all in `clear/agents/chat_agent.py`.
The debate steps come from `run_debate` in `clear/orchestrator.py`, and their model calls from
`_generate_text` in `clear/llm.py`. The investigations and the Mediator's checks use
`run_tool_loop` in `clear/agents/chat_agent.py`.

## How failures and outcomes appear

| Level | Meaning | Example |
|---|---|---|
| `WARNING` | A failure the code handled, such as a tool error the agent can act on, or Mediator checks that stopped early | Missing data, an invalid `row_id`, an exhausted lookup budget |
| `ERROR` | An exception left the step, with its message in `status_message` | A provider error, an answer cut at the token limit, an unknown evidence ID |

An answered request has `outcome = "answered"` and the tools it used in its metadata. A failed
request is marked `ERROR` on the trace and on the step where it started. The debate's
`stop_reason` says how it ended. `no_pending_objections` means nothing was left to answer,
`max_rounds_reached` means Defense gave its final answer, and `error` means a turn failed twice,
so the valid turns are kept and the Mediator does not run. To find a failure, filter the traces
by level in Langfuse and follow the trace down to the step marked `ERROR` or `WARNING`.

### A failure we found and what we changed

In test alert 4208632 (trace `cf854d8e7e966b887326d266215c8996`, 29 Dec), both `mediator`
steps are marked `ERROR` with "mediation must assess every prosecution finding": the Mediator
assessed only finding 1 of 3. The schema allowed a list with a single item. We changed it to one
required key per finding (`finding_1` to `finding_N`), and the retry is now told what was
missing. Every later run assessed every finding.

## Policy

Prompts and responses are recorded, locally and in the public deployment (`TRACE_CONTENT=true`),
because the data is the synthetic IBM AML dataset, with no real people. For real customer data,
set `TRACE_CONTENT=false`. Inputs and outputs are then replaced by
`[hidden: TRACE_CONTENT=false]`, and timing, tokens, models, levels and errors are still
recorded. Traces are kept for 30 days, the data period of the Langfuse Hobby plan, in the EU
region. The app's data notice tells users this. API keys are never recorded.

## Token caching

For Anthropic calls, `input` is the uncached input, and `cache_creation_input_tokens` and
`cache_read_input_tokens` are counted apart; their sum is the total input. The tool loops of
Prosecution, Defense and the Mediator's checks request five-minute caching (`cache_requested`
in the generation's metadata), and a nonzero cache read confirms reuse. The chat, drafts,
revisions, debate turns and the Mediator's assessment do not. `PROMPT_CACHING=false` in `.env`
turns it off.

## Configuration

Add the keys to `.env`. Without them the app works, with no traces. Tracing also stays off in
the offline tests.

```dotenv
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
TRACE_CONTENT=true
```

The app turns tracing on with `tracing.enable()` in `app/main.py` and sends each request's trace
when it finishes (`tracing.flush()`). The evaluation scripts do the same for `--live` runs, and
without keys they print a warning and keep local results only. To check the connection without
a model call:

```bash
uv run python -B clear/evaluation/run_evaluation.py --check-langfuse
```

It sends one diagnostic trace, named `clear-check-...`, to the team's Langfuse project.
