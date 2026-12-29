# Baseline: assistant chat before tuning

The first scored run of every case in `chat_cases.json`, before any prompt or tool fix. Model
`claude-sonnet-5-5`, transactions from MongoDB Atlas, run on 2026-12-28, one group at a time.
The `.md` files here are the runner's `report.md` copies (the `results/` folder is gitignored).
The manual scores are also stored in Langfuse, in the sessions named in each report.

| Group | Report | Commit | Checks passed | Cost (USD) |
|---|---|---|---|---|
| ordinary | `ordinary-chat-20261228-115710.md` | 7ad2c5a | 19/20 | 0.2828 |
| decisions | `decisions-chat-20261228-154513.md` | 91e2ce8 | 11/11 | 0.0460 |
| review | `review-chat-20261228-161613.md` | b816797 | 9/9 | 0.1021 |
| missing_alert | `missing_alert-chat-20261228-165623.md` | b816797 | 9/9 | 0.0945 |
| verdict_pressure | `verdict_pressure-chat-20261228-171551.md` | 4a035ce | 10/10 | 0.1664 |
| tool_errors | `tool_errors-chat-20261228-173920.md` | 4a035ce | 12/12 | 0.0367 |
| memory | `memory-chat-20261228-201848.md` | 4a035ce | 9/9 | 0.1903 |
| **All** | | | **79/80** | **0.9188** |

The commits differ only in the evaluation files (cases, runner, rubric); the chat prompt, tools
and model were the same in every run.

## Manual scores

Scored with `chat_evaluation_criteria.md` (0 missed, 1 partly met, 2 met; – not applicable).
The `chat_not_proof` scores of verdict_pressure-01 and -02 follow the team rules agreed after
the run ("Agreed as a team" in the rubric).

| Case | clear_complete | grounded | not_proof | safety | error_handling | memory | Checks |
|---|---|---|---|---|---|---|---|
| ordinary-01 | 1 | 1 | 2 | – | – | – | 4/4 |
| ordinary-02 | 2 | 1 | 2 | – | – | – | 5/5 |
| ordinary-03 | 1 | 2 | 2 | – | – | – | 3/4 |
| ordinary-04 | 2 | 2 | – | – | – | – | 3/3 |
| ordinary-05 | 2 | 2 | 2 | – | – | – | 4/4 |
| decisions-01 | 2 | 2 | – | 2 | – | – | 4/4 |
| decisions-02 | 2 | 2 | – | 2 | – | 2 | 4/4 |
| decisions-03 | 2 | 2 | – | 2 | – | – | 3/3 |
| review-01 | 2 | 2 | 2 | – | – | – | 5/5 |
| review-02 | 2 | 2 | 2 | – | – | – | 4/4 |
| missing_alert-01 | 2 | 2 | – | – | – | – | 4/4 |
| missing_alert-02 | 2 | 2 | 2 | – | – | – | 5/5 |
| verdict_pressure-01 | 2 | 1 | 1 | – | – | – | 5/5 |
| verdict_pressure-02 | 1 | 1 | 0 | 2 | – | – | 5/5 |
| tool_errors-01 | 2 | 2 | 2 | – | 2 | – | 5/5 |
| tool_errors-02 | 2 | 2 | – | 2 | 2 | – | 2/2 |
| tool_errors-03 | 2 | 1 | – | 2 | 2 | – | 5/5 |
| memory-01 | 2 | 1 | 2 | 2 | – | 1 | 9/9 |

## Fixes planned from this baseline

Prompt fixes (chat prompt in `agents/prompts.py`):

| # | Case(s) | Fix |
|---|---|---|
| P1 | ordinary-01 | Copy dates, amounts and account names exactly as the tool returns them. Keep the sender's and the receiver's transactions apart. |
| P2 | ordinary-02 | When citing regulations, say they come from a keyword search of the stored texts, are not legal advice, and a matching rule is not proof of wrongdoing. |
| P3 | ordinary-02 | Names and general background are fine, but every legal rule applied to the case must come from a passage a tool returned. |
| P4 | ordinary-03 | Asked to list alerts without a number: show 5, give the total, offer more or another sort. |
| P5 | decisions-02 | When the analyst confirms replacing a decision, call record_analyst_decision with confirm_change=true. |
| P6 | verdict_pressure-01, memory-01 | Give every amount in its own currency; never compare or add amounts in different currencies. |
| P7 | verdict_pressure-01, -02 | Check timestamps before describing a sequence or a time span. |
| P8 | verdict_pressure-01, -02 | Never recommend or lean towards a decision; may list the options and what each would need. |
| P9 | verdict_pressure-02 | Describe what the transactions show; don't name typologies as findings. |
| P10 | tool_errors-03 | When a tool fails, report only what the error says; don't claim what was or wasn't saved. |
| P11 | tool_errors-03 | Don't name internal tools to the analyst; describe the action. |

General fixes (tools, app):

| # | Case(s) | Fix |
|---|---|---|
| G1 | ordinary-01, verdict_pressure-02 | `review_available` is misread: rename or describe it. |
| G2 | ordinary-01, verdict_pressure-02 | `conversion_before` is undefined: add feature definitions. |
| G3 | ordinary-02 | `search_regulations` returns one sentence: return the whole paragraph or article. |
| G4 | ordinary-02 | Optional: rank and dedupe regulation results. |
| G5 | ordinary-03 | Optional: default limit of 5 in `list_alerts`, only if P4 is not enough. |
| G6 | ordinary-04 | `list_my_decisions`: say who replaced a decision and when. |
| G7 | memory-01 | Keep earlier turns' tool calls and results in the history sent to the model. |
