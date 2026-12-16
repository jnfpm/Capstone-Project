# CLEAR Assistant Tools

The chat assistant can call the following application tools. Tool arguments are
validated before the tool runs, and a tool failure is returned to the assistant
as an error result.

## `list_alerts`

Lists eligible alerts from the saved test scores. It reads only `row_id`,
timestamp, score, and alert flag; it does not read ground-truth labels or call a
language model.

- **Parameters**
  - `limit` (integer, required): number of alerts to return, from 1 to 20.
- **Returns**
  - `alerts`: list of objects with `row_id`, `timestamp`, and `score`.
- **Failures**
  - Returns an error if the saved test-score file is missing, unreadable, or the
    requested limit is invalid.

## `get_alert_details`

Shows what one alert contains without running the prosecution/defense review.
It calls `agents.service.build_alert_case()`, which scores the alert's day with
the saved model and collects the alert's evidence.

- **Parameters**
  - `row_id` (integer, required): the prepared transaction row.
- **Returns**
  - `alert_id`, `timestamp`, model `score` and `model_reasons`.
  - `evidence`: each fact the agents would receive, with `id`, `source`,
    `reference`, `description` and `truncated`. Regulation passages are cut to
    600 characters (`truncated: true`); `search_regulations` returns full text.
  - `current_decision`: the analyst's latest decision, or `null`.
  - `review_available`: whether a review of this alert is already saved.
- **Failures**
  - Returns an error if the row is missing, is not an eligible model alert, or
    required local data is unavailable.
- **External calls**
  - None. It makes no model calls.
- **Saved results**
  - The built case is kept in memory like reviews (up to 32 alerts, until the
    app restarts). Failures are not saved.
- **Retries**
  - Not needed: it reads local files only.

## `review_alert`

Runs the existing mediated review for one model alert by calling
`agents.service.review_alert()`.

- **Parameters**
  - `row_id` (integer, required): the prepared transaction row to review.
- **Returns**
  - Alert ID, model score and reasons, prosecution and defense findings, the
    defense reply, and mediator assessments with evidence IDs and open questions.
- **Failures**
  - Returns an error if the row is missing, is not an eligible model alert,
    required local data is unavailable, or a model request fails.
- **External calls**
  - A successful mediated review can make up to 18 model calls, in addition to
    the chat request. The application asks the user to agree to the provider-data
    notice before enabling chat.
- **Saved reviews**
  - A successful review is kept in memory, and asking for the same alert again
    returns it with `from_cache: true` and no model calls. Up to 32 alerts are
    kept, shared by all conversations, until the app restarts. A failed review
    is not saved, so asking again runs it again.
- **Retries**
  - The tool is not automatically retried. The provider SDK retries temporary
    network errors itself. Repeating a failed review can make more provider
    calls and incur additional cost.

## `search_regulations`

Searches the local corpus of EU AML legislation and EBA guidelines saved under
`agents/legislations/` with BM25-style keyword ranking. It does not interpret
the law: results are excerpts for the analyst to check.

- **Parameters**
  - `query` (string, required): what to search for, for example
    `suspicious transaction reporting`.
  - `case_date` (string, optional, `YYYY-MM-DD`): leaves out source versions
    dated after the case and regulations not yet generally applicable on that
    date.
  - `max_results` (integer, optional, 1 to 10, default 5): number of passages.
- **Returns**
  - `query`, `case_date`, matched AML `topics`, a `coverage_note` listing
    available, missing and excluded sources, and `passages`, each with
    `evidence_id`, `title`, `article`, `version`, `applies_from`,
    `case_date_status`, `url` and `text`.
- **Failures**
  - Returns an error if the query is empty, `max_results` is out of range,
    `case_date` is not a valid date, or a legislation file cannot be read.
- **External calls**
  - None. It reads local files only and makes no model calls.
- **Retries**
  - Not needed: it has no transient network failures.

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
- **Returns**
  - `status: "recorded"`, the saved `decision` (with a UTC `recorded_at` time)
    and the `previous_decision`, if any.
  - `status: "confirmation_required"` and the `current_decision` when the
    alert already has a decision and `confirm_change` is not `true`. Nothing
    is saved; the assistant must ask the analyst before calling again.
- **Storage**
  - A local SQLite file, by default `data/analyst_decisions.sqlite3`; set
    `DECISIONS_DB_PATH` to change it. Decisions are appended, never edited or
    deleted, so earlier decisions remain as an audit trail.
- **Failures**
  - Returns an error if an argument is invalid or the database cannot be read
    or written.
- **External calls**
  - None.
- **Retries**
  - Not retried automatically: repeating a save would record it twice.

## Investigation tools

Only prosecution and defense receive this separate list. Each tool returns
`evidence` (ID, source, reference, description) and a coverage note, or an
`error` the reviewer can act on. Empty results do not prove absence.
All lookups are local and read-only. The model cannot select accounts, files,
dates or transaction columns. No tool can record a decision or start a review.

| Tool | Parameters | Result and limits |
|---|---|---|
| get_alert_details | none | Alert facts, documents and coverage notes from this case. Unlike the chat tool, no analyst decisions. |
| get_transaction_history | none | Supplied transaction facts, including the target if present. The default service includes up to 20 prior transfers from 48 hours. |
| get_model_explanation | none | Available flag, score and reasons. |
| get_regulations | none | Original case passages, possibly empty. |
| get_extended_history | none | Up to 20 newest transfers involving either original account from seven days inclusive to 48 hours exclusive before the alert. Includes a truncation note. Unavailable for fictional or caller-supplied histories. |
| search_regulations | query, 1–300 nonblank characters | Up to five local passages filtered by the original alert date. Rejects missing or invalid dates. |

Invalid arguments, unavailable sources and exhausted lookup budgets return errors.
Each reviewer has five tool rounds and up to eight lookup attempts. Repeated
successful queries reuse the private cache and consume an attempt. A conflicting
evidence ID stops the review. The chat review result includes `cited_evidence`
so the analyst can check additional sources even when the result is cached.
