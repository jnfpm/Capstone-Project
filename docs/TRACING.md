# Tracing

CLEAR records what happens in each chat request with
[Langfuse Cloud EU](https://cloud.langfuse.com), through its Python SDK
(`langfuse==5.3.0`). All Langfuse code is in `clear/tracing.py`; other modules
use its helpers.

## What a trace contains

Every analyst message produces **one trace**, named `chat-turn`, linked to its
conversation by a session ID. A conversation starts when the app opens or the
selected alert changes.

```
chat-turn                          trace: question, answer, outcome, tools used
├─ chat-model-call                 generation: model, messages, response, tokens, stop reason
├─ review_alert                    tool: arguments, result
│  ├─ prosecution report
│  │  ├─ chat-model-call           investigation: the model chooses a lookup
│  │  ├─ get_transaction_history   tool: one span per lookup (up to 8)
│  │  ├─ ...                       up to 6 model calls in the investigation
│  │  ├─ prosecution draft         step: model call + parsing + evidence-ID checks
│  │  │  └─ model-call             generation
│  │  └─ prosecution revision
│  │     └─ model-call
│  ├─ defense report               (same as prosecution)
│  ├─ debate
│  │  ├─ defense_reply
│  │  │  └─ model-call
│  │  ├─ prosecution_rebuttal      metadata: pending finding numbers
│  │  │  └─ model-call
│  │  └─ defense_response          only for pending findings
│  │     └─ model-call
│  └─ mediator                     only after a successful debate; metadata: attempt
│     ├─ mediator investigation    its checks, made once (warning if they stopped early)
│     │  ├─ chat-model-call        the model chooses a check
│     │  ├─ compare_transactions   tool: one span per check (up to 6)
│     │  └─ ...
│     └─ model-call                the assessment
└─ chat-model-call                 generation: final answer
```

A review started from the case page has its own trace, `case-review`, with the same
`prosecution report`, `defense report`, `debate` and `mediator` steps directly under it.
`scripts/run_agent_review.py` creates an `agent-review` trace the same way. A second
mediator attempt is a second `mediator` step with `attempt: 2`; it has no investigation of
its own, because it reuses the checks of the first.

Every observation records its timing. The `debate` observation also records
`rounds_completed`, `stop_reason` and `failed_stage`.

- `no_pending_objections` — Prosecution responded and no final Defense turn
  was needed. Both rounds count as complete.
- `max_rounds_reached` — Defense answered the remaining points in round two.
- `error` — a turn failed. Check `failed_stage`. Earlier valid turns are
  preserved and automatic mediation is skipped.

The [manual debate runner](../clear/evaluation/evaluation_criteria.md#run-a-debate)
creates a separate `debate-evaluation-<case>` trace. The same `debate` tree
sits directly under that trace, without chat or mediation. With `--from-run`,
the saved reports appear in the trace output without new investigation calls.

| Where | Source |
|---|---|
| Trace (`chat-turn`) | `run_chat_turn` in `clear/agents/chat_agent.py` |
| Chat model calls | `_run_anthropic_turn` / `_run_google_turn` in `clear/agents/chat_agent.py` |
| Tool calls | `execute_tool` in `clear/agents/chat_agent.py` |
| Debate steps | `run_debate` in `clear/orchestrator.py` |
| Debate model calls | `_generate_text` in `clear/llm.py` |
| Investigation and mediator checks | `run_tool_loop` in `clear/agents/chat_agent.py`, called from `clear/tools/investigation_tools.py` and `clear/tools/mediator_tools.py` |
| Case page review trace (`case-review`) | `app/pages/case.py` |

## How failures appear

| Level | Meaning | Example |
|---|---|---|
| `WARNING` | A failure the code handled: the tool returned an error the assistant can explain | Missing data, invalid `row_id` |
| `ERROR` | An exception left that step; the message is in `status_message` | Provider error, response cut at the token limit, a report citing an unknown evidence ID |

How each request ended:
- An answered request has `metadata.outcome = "answered"` and the tools it used.
- A failed request is marked `ERROR` on the `chat-turn` trace, and on the step where the failure started.

To find a failure, filter traces by level in Langfuse, open the trace, and
follow it down to the step marked `ERROR` or `WARNING`.

## Policies

### Investigation cache metrics

For Anthropic calls, `input` in a generation is ordinary uncached input.
`cache_creation_input_tokens` and `cache_read_input_tokens` are separate
counts. Sum the three once to match the evaluation report's total input.
Check `cache_requested` on investigation generations and look for nonzero
cache reads to confirm reuse. Only the Prosecution and Defense tool loops
request five-minute caching. Analyst chat, drafting, editing, replies and
mediation do not request caching. The evaluation runner records estimated
Opus 5.5 costs in each role's metadata when usage is complete.

- **Prompts and responses are recorded**, locally and in the public deployment
  (`TRACE_CONTENT=true`). The application uses the synthetic IBM AML dataset,
  which contains no real people. For real customer data, set
  `TRACE_CONTENT=false`. Inputs and outputs are then replaced with
  `[hidden: TRACE_CONTENT=false]`. Timing, tokens, models, levels and errors
  are still recorded.
- **Traces are kept for 30 days.** This is the data-access period of the
  Langfuse Hobby plan.
- **Data stays in the EU.** The project uses the EU region,
  `https://cloud.langfuse.com`.
- **Users are told.** The app's data notice says that conversations are
  recorded for monitoring for 30 days.
- **Never recorded:** API keys.

## Configuration

Add to `.env`:

```dotenv
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
TRACE_CONTENT=true
```

Tracing is turned on by `tracing.enable()` in the Streamlit app (`app/main.py`).
It stays off when:
- the Langfuse keys are missing, in which case the app still works without traces;
- the code runs in offline tests or the offline check for case 05.

The evaluation runner also calls `tracing.enable()` for `--live` runs.
Each case produces one `evaluation-<case>` trace. Cases in the same run
share a session ID based on the local results folder. Open each role to
inspect its tool calls, draft and revision. With content enabled, the root
output includes both final reports with their original evidence IDs.
Failed reports mark the trace as an error. The runner flushes after each case.
Without keys the runner prints a warning and keeps local results only.

To check the connection without a model call, run this from the repository root:

```powershell
uv run --locked --isolated --no-editable python -B clear/evaluation/run_evaluation.py --check-langfuse
```

Look for the printed `clear-check-...` name in the team's Langfuse traces.
This sends a diagnostic trace only. Each live run reads its own configuration.

The app sends each request's trace when the request finishes (`tracing.flush()`).
