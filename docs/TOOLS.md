# CLEAR Tools

Three agents call tools, and each one has its own list. The model chooses which tool to call
and when; the code only runs it. Tool arguments are validated before the tool runs, and a
tool failure is returned to the agent as an error result it can act on, never as a crash.

| Agent | Tools | Changes data? |
|---|---|---|
| [Assistant](#list_alerts) (the chat) | `list_alerts`, `get_alert_details`, `review_alert`, `get_review`, `search_regulations`, `list_my_decisions`, `record_analyst_decision` | Only `record_analyst_decision` saves a decision, and it asks before replacing one. `review_alert` saves a completed review |
| [Prosecution and Defense](#investigation-tools) | `get_alert_details`, `get_transaction_history`, `get_model_explanation`, `get_regulations`, `get_extended_history`, `search_regulations` | No, read only |
| [Mediator](#mediator-tools) | `compare_transactions`, `get_debate_point`, `get_evidence` | No, read only |

The investigation tools have the same names as two assistant tools (`get_alert_details`,
`search_regulations`) but are separate functions, in `clear/tools/investigation_tools.py`.

Transactions, analyst decisions and completed reviews are read and written through the store
(`clear/store.py`): MongoDB Atlas when `MONGODB_URI` is set, local files
otherwise. The app creates one store per browser tab and gives every tool that
store, so the tools do not know which one is in use. See
[Failures and retries](#failures-and-retries) and `docs/ARCHITECTURE.md`.

## `list_alerts`

Lists eligible alerts from `modelling/runtime_data/alerts.parquet`, which
`scripts/export_runtime_data.py` copies from the saved test scores with only
`row_id`, timestamp and score: the file holds no ground-truth label. Each
alert's amount in USD comes from `modelling/runtime_data/test_meta.parquet`, matched by
`row_id`. It does not call a language model or the store.

- **Parameters**
  - `limit` (integer, required): number of alerts to return, from 1 to 20.
  - `sort_by` (string, optional, default `date`): `date`, `score` or
    `amount`. The analyst can ask for the riskiest alerts (`score`) or the
    largest transfers (`amount`).
  - `order` (string, optional): `asc` or `desc`. Without it, `date` lists the
    oldest first, and `score` and `amount` the highest first.
- **Returns**
  - `sort_by` and `order` as used, and `total_alerts`, the number of eligible
    alerts, so the assistant can offer to show more.
  - `alerts`: list of objects with `row_id`, `timestamp`, `score` and
    `amount_usd` (rounded to cents; `null` if the amount is missing).
  - Ties are ordered by time, then by score, so the same call always returns
    the same alerts.
- **Failures**
  - Returns an error if either file is missing or unreadable, or if `limit`,
    `sort_by` or `order` is invalid.

## `get_alert_details`

Shows what one alert contains without running the prosecution/defense review.
It calls `clear.service.build_alert_case()`, which scores the alert's day with
the saved model and the files in `modelling/runtime_data/`, and collects the alert's
evidence: its own transaction and up to 20 transfers from the prior 48 hours,
read from the store.

- **Parameters**
  - `row_id` (integer, required): the prepared transaction row.
- **Returns**
  - `alert_id`, `timestamp`, model `score` and `model_reasons`.
  - `reason_definitions`: a plain-language definition of each feature named in
    `model_reasons` (`clear/feature_definitions.py`, which follows the data
    dictionary in `modelling/pipeline/02_PREPROCESSING.py`).
  - `evidence`: each fact the agents would receive, with `id`, `source`,
    `reference`, `description` and `truncated`. Regulation passages are cut to
    600 characters (`truncated: true`); `search_regulations` returns full text.
  - `current_decision`: the analyst's latest decision, or `null`.
  - `saved_review`: whether a completed review of this alert is saved in the
    store (`get_review` reads it). `false` only means none is saved yet:
    `review_alert` can still run one.
- **Failures**
  - Returns an error if the row is missing, is not an eligible model alert,
    required local data is unavailable, or the store cannot be reached.
- **External calls**
  - No model calls. With `MONGODB_URI` set, it reads the transactions and the
    current decision from MongoDB Atlas.
- **Saved results**
  - The built case is kept in memory (up to 32 alerts, until the app
    restarts). Failures are not saved.
- **Retries**
  - The MongoDB driver retries a failed read once; see
    [Failures and retries](#failures-and-retries).

## `review_alert`

Runs the full review of one model alert by calling `clear.service.review_alert()`:
independent prosecution and defense reports, a two-round debate (defense reply,
prosecution rebuttal and, if points are still open, a final defense response)
and the mediator's assessment. A completed review is saved in the store.

- **Parameters**
  - `row_id` (integer, required): the prepared transaction row to review.
- **Returns**
  - One review document: `row_id`, `alert_id`, `reviewed_at` (UTC), `provider`,
    `model`, `complete`, `rounds_completed`, `stop_reason`, `failed_stage`, model
    `score` and `model_reasons`, the `prosecution` and `defense` findings, the
    debate turns `defense_reply`, `prosecution_rebuttal` and `defense_response`
    (an empty list for a turn that did not happen), the `mediation`
    assessments (each with a `debate` line written by code from the recorded
    positions), `mediation_open_questions` (questions for the whole case),
    `mediation_summary` (the mediator's short case summary), and
    `cited_evidence`: every evidence item any turn cites.
  - `from_saved_review`: `true` when the review comes from the store.
  - `warning`, only when the review is incomplete or could not be saved.
- **Complete and incomplete reviews**
  - A review is complete when the debate ended with `max_rounds_reached` or
    `no_pending_objections` and the mediator assessed it.
  - If a debate turn fails, or the mediator fails twice, the result has
    `complete: false`, names the `failed_stage`, keeps only the turns that
    passed validation, has no mediation, and is not saved.
- **Failures**
  - Returns an error if the row is missing, is not an eligible model alert,
    required local data is unavailable, the store cannot be reached, or a
    model request fails before the debate.
  - If a complete review cannot be saved, it is still returned, with a
    `warning`: the model calls are not thrown away.
- **External calls**
  - A new review can make up to 30 model calls, in addition to the chat
    request: up to 26, plus 4 if every debate turn and the mediator's answer
    have to be asked again. The 26 are: up to 6 for each side's investigation,
    2 for each report (a draft and an edit), 3 debate turns, up to 6 for the
    mediator's checks and 1 for its assessment. The application asks the user
    to agree to the provider-data notice before enabling chat. A saved review
    makes none.
- **Saved reviews**
  - Saved in the store (`reviews` in MongoDB, or the local SQLite file), so
    they are shared by every tab and survive a restart. A saved review is never
    edited; the newest one is current, and it is reused even if the model in
    `.env` changes later.
- **Retries**
  - The tool is not automatically retried. Inside the review, each debate turn
    and the mediator are asked once more if the answer is rejected or the call
    fails; the mediator's second attempt is told why its first answer was
    rejected, and reuses the checks it made before the first one. The provider SDK retries temporary network errors itself. Repeating a failed or incomplete review makes new
    provider calls and incurs additional cost.

## `get_review`

Reads the saved review of one alert, so the assistant can answer follow-up
questions ("why did the mediator find this not supported?") without running
the review again. It never starts a review.

- **Parameters**
  - `row_id` (integer, required): the alert.
- **Returns**
  - `status: "found"` and `review`: the document `review_alert` saved (see above).
  - `status: "not_reviewed"` and a `message` when the alert has no saved review;
    the assistant should ask the analyst before running `review_alert`.
- **Failures**
  - Returns an error if `row_id` is not an integer or the store cannot be reached.
- **External calls**
  - No model calls. With `MONGODB_URI` set, one read from MongoDB Atlas.
- **Retries**
  - The MongoDB driver retries a failed read once; see
    [Failures and retries](#failures-and-retries).

## `search_regulations`

Searches the local corpus of EU AML legislation and EBA guidelines saved under
`clear/legislations/` with BM25-style keyword ranking. It does not interpret
the law: results are excerpts for the analyst to check.

- **Parameters**
  - `query` (string, required): what to search for, for example
    `suspicious transaction reporting`.
  - `case_date` (string, optional, `YYYY-MM-DD`): leaves out source versions
    dated after the case and regulations not yet generally applicable on that
    date.
  - `max_results` (integer, optional, 1 to 10, default 5): number of matched
    passages to look for; hits in the same article are returned as one entry.
- **Returns**
  - `query`, `case_date`, matched AML `topics`, a `coverage_note` listing
    available, missing and excluded sources, and `passages`, one entry per
    article, each with `evidence_ids`, `title`, `article`,
    `matched_paragraphs`, `version`, `applies_from`, `case_date_status`, `url`,
    `text`, `shortened` and `also_in`.
  - `text` is the whole article the match is in, so a list item comes with the
    sentence that introduces it. An article longer than 4,000 characters keeps
    its opening, the matched paragraphs and the paragraphs nearest to them, with
    `[…]` for each gap, and `shortened: true`. Recitals are returned as matched.
  - An article whose text is identical in another source (the 2015/849
    directive and its consolidated version) is returned once; `also_in` names
    the other source.
  - The debate agents still receive the retriever's single matched passages;
    only this chat tool widens them to the article.
- **Failures**
  - Returns an error if the query is empty, `max_results` is out of range,
    `case_date` is not a valid date, or a legislation file cannot be read.
- **External calls**
  - None. It reads local files only and makes no model calls.
- **Retries**
  - Not needed: it has no transient network failures.

## `list_my_decisions`

Lists the alerts the signed-in analyst has made a decision on, so they can ask
what they have decided so far. It reads the decision history from the store and
keeps that analyst's decisions only.

- **Parameters**
  - `limit` (integer, optional, default 20): how many alerts to return, from 1
    to 50.
  - There is no analyst parameter. As with `record_analyst_decision`, the name
    comes from the analyst signed in to the app, never from the model.
- **Returns**
  - `analyst`: the signed-in analyst.
  - `total_alerts`: how many alerts they have decided on, even beyond `limit`,
    and `shown`, how many are listed.
  - `decisions`: newest first, each alert once, with `row_id`, the analyst's
    latest `decision` on it, its `note`, `recorded_at` (UTC), and
    `is_current`: `false` when a later decision, by anyone, replaced it.
    `replaced_by`: who replaced it, with which decision and when (`analyst`,
    `decision`, `recorded_at`); `null` while it is current.
  - It lists saved decisions only, not alerts where a review was run.
- **Failures**
  - Returns an error if no analyst is signed in, `limit` is invalid, or the
    store cannot be read.
- **External calls**
  - MongoDB Atlas, when `MONGODB_URI` is set. No model calls.
- **Retries**
  - The MongoDB driver retries a failed read once; see
    [Failures and retries](#failures-and-retries).

## `record_analyst_decision`

Saves the analyst's decision on an alert. This is the only tool that changes
application data. The assistant calls it only when the analyst explicitly
states a decision; the agents never decide.

- **Parameters**
  - `row_id` (integer, required): the alert.
  - `decision` (string, required): `escalate`, `dismiss` or `needs_more_info`.
  - `note` (string, optional, up to 2000 characters): the analyst's reason.
  - `confirm_change` (boolean, optional, default `false`): must be `true` to
    replace a decision the alert already has.
  - There is no analyst parameter. The decision is saved under the analyst
    signed in to the app (`app/auth.py`), so the model cannot record a
    decision under someone else's name; an `analyst` argument is ignored.
- **Returns**
  - `status: "recorded"`, the saved `decision` (with a UTC `recorded_at` time
    and the `analyst` who made it) and the `previous_decision`, if any.
    Decisions saved before analysts were recorded have an empty `analyst`.
  - `status: "confirmation_required"`, the `current_decision` and a `message`
    when the alert already has a decision and `confirm_change` is not `true`.
    Nothing is saved; the assistant must ask the analyst before calling again.
- **Storage**
  - With `MONGODB_URI` set, the `analyst_decisions` collection of the `clear`
    database in MongoDB Atlas, one document per decision, numbered by a counter
    so that decisions made in the same second keep their order. Otherwise a
    local SQLite file, by default `data/analyst_decisions.sqlite3`; set
    `DECISIONS_DB_PATH` to change it. Either way, decisions are appended,
    never edited or deleted, so earlier decisions remain as an audit trail.
- **Failures**
  - Returns an error if an argument is invalid, no analyst is signed in, or
    the database cannot be read or written. Nothing is saved in any of these.
- **External calls**
  - MongoDB Atlas, when `MONGODB_URI` is set. No model calls.
- **Retries**
  - The tool is not retried: calling it again would record the decision twice.
    The MongoDB driver retries each single-document write once after a network
    error, and never applies a retried write twice.

## Investigation tools

Only prosecution and defense receive this separate list. Each tool returns
`evidence` (ID, source, reference, description) and a coverage note, or an
`error` the reviewer can act on. Empty results do not prove absence.
All lookups are read-only; the transaction lookups read the store. The model cannot select accounts, files,
dates or transaction columns. No tool can record a decision or start a review.

| Tool | Parameters | Result and limits |
|---|---|---|
| get_alert_details | none | Alert facts, documents and coverage notes from this case. Unlike the chat tool, no analyst decisions. |
| get_transaction_history | none | Supplied transaction facts, including the target if present. The default service includes up to 20 prior transfers from 48 hours. |
| get_model_explanation | none | Available flag, score and reasons. |
| get_regulations | none | Original case passages, possibly empty. |
| get_extended_history | none | Up to 20 newest transfers involving either original account from seven days inclusive to 48 hours exclusive before the alert, read from the same store as the case. The coverage note states the subsample limitation and whether the result was truncated. Unavailable for fictional or caller-supplied histories. |
| search_regulations | query, 1–300 nonblank characters | Up to five local passages filtered by the original alert date. Rejects missing or invalid dates. |

Invalid arguments, unavailable sources and exhausted lookup budgets return errors.
Each reviewer has five tool rounds and up to eight lookup attempts. Repeated
successful queries reuse the private cache and consume an attempt. A conflicting
evidence ID stops the review. The chat review result includes `cited_evidence`
so the analyst can check additional sources even when the result is cached.

## Mediator tools

The mediator receives its own list, in `clear/tools/mediator_tools.py`. Before it
writes the assessment, it checks the finished debate. The model chooses which
tools to call and in what order, or calls none. It starts from the numbered
prosecution findings, the evidence each one cites, a one-line record of the
debate on each, and the references of the transfers in the case. All three
tools only read the case already assembled for the debate. They never read the
store and cannot add evidence. Evidence IDs use the same short labels (`E1`,
`E2`…) as the assessment prompt.

| Tool | Parameters | Result and limits |
|---|---|---|
| compare_transactions | references: 2–6 different transfer references, such as `transaction in-1-16e990e6`, or the alert's own reference | The transfers in time order with timestamp, amount paid and currency, `amount_usd`, sender, receiver and the evidence ID of each fact. Also the time between consecutive transfers, a `link` when the receiver of one transfer sent the next, and whether the payment currencies match. Different or missing currencies are marked "not directly comparable". Transfers without a readable timestamp are listed apart. |
| get_debate_point | finding: one prosecution finding number | The claim and the evidence it cites, then the position, claim and evidence of each later turn (or no reply). Also whether the point stayed open after the rebuttal, had no final defense response, or was an objection the prosecution did not answer. These flags come from the same code that runs the debate. |
| get_evidence | ids: 1–10 evidence IDs | The full source, reference and text of each, plus the IDs that do not exist. |

Invalid arguments, unknown references and an exhausted budget return errors
that the mediator can act on. It has five tool rounds and up to six lookups.
Invalid arguments are rejected before a lookup is counted; an unknown transfer
reference or evidence ID still uses one. The
checks run once per review: when the assessment is rejected and asked again,
the second attempt reuses them. The lookups made, and the full result of each
transfer comparison, go into the assessment prompt as "Your checks before this
step". The prompt marks them as not being evidence, so the assessment still
cites the original evidence and the same validation applies. If the checks
fail, the assessment goes ahead without them and the prompt says they stopped
early. Offline tests and the offline probe pass a fake model and skip the
checks, as they do for prosecution and defense. Each lookup is a tool span
under `mediator investigation` in the Langfuse trace.

## Failures and retries

- **Coverage.** The store holds the model's account-based subsample. History is
  complete for the sampled (seed) accounts only, and every transaction coverage
  note begins `Source: account-based subsample; history complete for seed
  accounts only`. An empty history is not proof that no transfer happened.
- **Unreachable database.** The MongoDB client waits at most 5 seconds for the
  server. The driver then retries a failed read, or a failed single-document
  write, once.
- **What reaches the tools.** Any remaining failure is one of
  `store.STORE_ERRORS` (`OSError`, `sqlite3.Error`, `duckdb.Error`,
  `PyMongoError`). The chat tools and the investigation tools catch these and
  return an error result that names the problem, so the assistant or reviewer
  can report it; the page does not crash.
- **Missing local data.** Without `MONGODB_URI` and without
  `modelling/data/processed/`, a review states that the source data is missing; it
  does not treat the missing history as an empty one.
