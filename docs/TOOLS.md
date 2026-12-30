# CLEAR Tools

Three agents call tools, and each has its own list. The model chooses which tool to call and
when, and the code only runs it.

| Agent | Tools | Changes data? |
|---|---|---|
| [Assistant](#assistant-tools) (the chat) | `list_alerts`, `get_alert_details`, `review_alert`, `get_review`, `search_regulations`, `list_my_decisions`, `record_analyst_decision` | `record_analyst_decision` saves a decision and asks before replacing one. `review_alert` saves a completed review |
| [Prosecution and Defense](#investigation-tools) | `get_alert_details`, `get_transaction_history`, `get_model_explanation`, `get_regulations`, `get_extended_history`, `search_regulations` | No, read only |
| [Mediator](#mediator-tools) | `compare_transactions`, `get_debate_point`, `get_evidence` | No, read only |

Two investigation tools share a name with assistant tools (`get_alert_details`,
`search_regulations`), but they are separate functions in `clear/tools/investigation_tools.py`.

**Rules for every tool.** Arguments are validated before the tool runs. A failure is returned to
the agent as an `error` it can act on, never as a crash. Transactions, decisions and reviews are
read and written through the store (`clear/store.py`): MongoDB Atlas when `MONGODB_URI` is set,
local files otherwise. The MongoDB client waits at most 5 seconds for the server, and the driver
retries a failed read, or a failed single-document write, once, never applying a write twice.
Any remaining database error (`store.STORE_ERRORS`) is caught and returned as an error that
names the problem. Unless a tool says otherwise, it makes no model call.

**Coverage.** The database holds the model's account-based sample, so history is complete only
for the sampled accounts. Every history says so in its coverage note, and an empty history is
not proof that no transfer happened. When the local data is missing, the tool says so instead of
treating it as an empty history.

## Assistant tools

### `list_alerts`

Lists the alerts the model flagged, from `modelling/runtime_data/alerts.parquet` (no labels),
with each amount from `test_meta.parquet`. It does not read the store.

| | |
|---|---|
| Parameters | `limit` (1–20, required). `sort_by`: `date` (default), `score` or `amount`. `order`: `asc` or `desc` (by default the oldest date first, the highest score or amount first) |
| Returns | The alerts, each with its `row_id`, time, score and amount in USD, and the total number of alerts, so the assistant can offer more |
| Failures | A missing or unreadable file, or an invalid argument |

### `get_alert_details`

Shows what one alert contains, without running a review. It scores the alert's day with the
saved model (`clear.service.build_alert_case()`) and reads its transaction and up to 20
transfers from the 48 hours before it.

| | |
|---|---|
| Parameters | `row_id` (integer, required) |
| Returns | The score, the model's reasons with what each feature means, every fact the agents would receive, the current decision, and whether a review is already saved |
| Failures | The row is missing or not an eligible alert, local data is missing, or the store cannot be reached |

### `review_alert`

Runs the full review of one alert (`clear.service.review_alert()`): the two independent reports,
the two-round debate and the Mediator's assessment. A completed review is saved and reused.

| | |
|---|---|
| Parameters | `row_id` (integer, required) |
| Returns | The review: the two reports, the debate turns, the Mediator's assessment with its open questions and summary, and the evidence they cite. Also `complete`, the `stop_reason`, the model used, and a `warning` when the review is incomplete or could not be saved |
| Complete or not | Complete when the debate finished and the Mediator assessed it. Otherwise `complete: false`, with the stage that failed and only the turns that passed validation, and it is not saved |
| Failures | The row is missing or not eligible, data is missing, the store cannot be reached, or a model request fails before the debate. A complete review that cannot be saved is still returned, with a `warning` |
| Calls and retries | Up to 30 model calls for a new review, none for a saved one. The tool is not retried, because a new review costs new calls. Inside it, a rejected or failed turn is asked once more, and the provider SDK retries temporary network errors. The app asks the analyst to accept the data notice before the chat starts |
| Storage | Saved in the store, never edited, and reused even if the model in `.env` changes |

### `get_review`

Reads the saved review of one alert, so the assistant can answer follow-up questions without
running the review again. It never starts a review.

| | |
|---|---|
| Parameters | `row_id` (integer, required) |
| Returns | The saved review, or `not_reviewed`, after which the assistant asks the analyst before running `review_alert` |
| Failures | An invalid `row_id`, or the store cannot be reached |

### `search_regulations`

Searches the EU AML legislation and EBA guidelines in `clear/legislations/` with BM25 keyword
ranking. It does not interpret the law: the results are excerpts for the analyst to check.

| | |
|---|---|
| Parameters | `query` (string, required). `case_date` (`YYYY-MM-DD`, optional) leaves out texts dated after the case or not yet applicable. `max_results` (1–10, default 5) |
| Returns | Passages, one per article, each with its title, article, version, date status, link and text, and a note on which sources were searched or left out. Long articles are shortened around the match, and an article found in two sources is returned once |
| Failures | An empty query, an invalid `max_results` or `case_date`, or an unreadable file. It reads local files only, so it has no network failures to retry |

### `list_my_decisions`

Lists the alerts the signed-in analyst has decided on.

| | |
|---|---|
| Parameters | `limit` (1–50, default 20). There is no analyst parameter: the analyst is the one signed in, never chosen by the model |
| Returns | Their decisions, newest first, each alert once, with the decision, note and time, and who replaced it and when, if a later decision did |
| Failures | No analyst signed in, an invalid `limit`, or the store cannot be read |

### `record_analyst_decision`

Saves the analyst's decision on an alert, and is the only tool that changes a decision. The
assistant calls it only when the analyst states a decision. The agents never decide.

| | |
|---|---|
| Parameters | `row_id` (integer, required). `decision`: `escalate`, `dismiss` or `needs_more_info` (required). `note` (up to 2,000 characters). `confirm_change` (default `false`), which must be `true` to replace an existing decision. There is no analyst parameter: the decision is saved under the analyst signed in (`app/auth.py`), and an `analyst` argument is ignored |
| Returns | `recorded`, with the saved decision and the previous one, if any. Or `confirmation_required`, with the current decision, when the alert already has one and `confirm_change` is not `true`: nothing is saved, and the assistant must ask the analyst first |
| Storage | Decisions are only added, never edited or deleted, so earlier ones stay as an audit trail |
| Failures and retries | An invalid argument, no analyst signed in, or a database error, and then nothing is saved. The tool is not retried, because a repeat would record the decision twice |

## Investigation tools

Only Prosecution and Defense receive this list. Each tool returns `evidence` (ID, source,
reference, description) and a coverage note, or an `error`. The model cannot choose accounts,
files, dates or columns, and no tool can save a decision or start a review.

| Tool | Parameters | Result |
|---|---|---|
| `get_alert_details` | none | The alert's facts, documents and coverage notes, without analyst decisions |
| `get_transaction_history` | none | The case's transactions: the alert and up to 20 transfers from the 48 hours before it |
| `get_model_explanation` | none | Whether an explanation exists, the score and the reasons |
| `get_regulations` | none | The case's legal passages, possibly none |
| `get_extended_history` | none | Up to 20 newest transfers of either account from 7 days to 48 hours before the alert, with a note on whether it was cut. Not available for fictional cases |
| `search_regulations` | `query`, 1–300 characters | Up to five local passages, filtered by the alert's date |

Each reviewer has five tool rounds and up to eight lookups. A repeated query is answered from
its own cache but still counts. Invalid arguments, missing sources and an exhausted budget
return errors, and an evidence ID that conflicts with another stops the review.

## Mediator tools

The Mediator receives this list in `clear/tools/mediator_tools.py` and checks the finished
debate before its assessment, choosing which tools to call, in what order, or none. The tools
read only the case the debate already used, so they cannot add evidence. Evidence IDs use the
same short labels (`E1`, `E2`…) as the assessment prompt.

| Tool | Parameters | Result |
|---|---|---|
| `compare_transactions` | `references`: 2–6 different transfer references, such as `transaction in-1-16e990e6` | The transfers in time order, the time between them, who paid whom, and whether the currencies match, with the evidence ID of each fact |
| `get_debate_point` | `finding`: one finding number | The claim and its evidence, then each later turn's position, claim and evidence, and whether the point stayed open or an objection went unanswered |
| `get_evidence` | `ids`: 1–10 evidence IDs | The full source, reference and text of each, and the IDs that do not exist |

The Mediator has five tool rounds and up to six lookups. Invalid arguments are rejected without
using a lookup, but an unknown reference or ID uses one. The checks run once per review, and a
second attempt reuses them. Their results go into the assessment prompt, marked as not being
evidence, so the assessment still cites the original evidence. If the checks fail, the
assessment goes ahead without them. Offline tests use a fake model and skip the checks.
