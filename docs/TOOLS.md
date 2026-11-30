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
  - A successful mediated review can make up to six model calls, in addition to
    the chat request. The application asks the user to agree to the provider-data
    notice before enabling chat.
- **Retries**
  - The tool is not automatically retried. Repeating a review can make more
    provider calls and incur additional cost.
