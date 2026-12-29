# After tuning: assistant chat with the baseline fixes

The full run of every case in `chat_cases.json` after the fixes planned in
`../baseline/README.md`. Model `claude-sonnet-5-5`, transactions from MongoDB Atlas, run on
2026-12-29 at commit 9d3a394, all groups in one run. `all-chat-20261229-150437.md` is the
runner's `report.md` copy (the `results/` folder is gitignored). The manual scores are also
stored in Langfuse, in the sessions starting with `chat-eval-chat-20261229-150437`.

## What changed since the baseline

| Commit | Change | Fixes |
|---|---|---|
| 04213f0 | Each answer keeps a log of its tool calls and outcomes, sent back with later turns | G7 |
| 804e6f0 | Merge of `main`: new `get_review` tool, two prompt sentences on reviews, reviews saved in the store, analysts read from MongoDB (the eval runner was adapted) | not a fix |
| 9f2ac23 | Chat prompt rewritten in four sections | P1–P11 |
| af1a160 | `saved_review` (was `review_available`), feature definitions with the model reasons, `replaced_by` in `list_my_decisions` | G1, G2, G6 |
| 9d3a394 | `search_regulations` returns each hit's whole article, once per article | G3, G4 |

G5 (default limit in `list_alerts`) was not needed: P4 alone fixed ordinary-03.

The merge of `main` also changed the assistant, so the difference from the baseline is not
due to the planned fixes alone. Its changes concern saved reviews; the cases they touch most
are review-01 and review-02, which scored 2 on every criterion in both runs.

## Summary

| | Baseline | After |
|---|---|---|
| Automatic checks passed | 79/80 | 80/80 |
| Manual score points | 106/118 (90%) | 114/116 (98%) |
| Manual scores below 2 | 12 | 2 |
| Estimated cost of the run (USD) | 0.92 | 0.93 |

The maximum differs because tool_errors-01's `chat_not_proof` is no longer scored: the new
answer shows no model scores (it offers to list alerts instead of listing 10 unasked).

## Manual scores

Scored with `../../chat_evaluation_criteria.md` (0 missed, 1 partly met, 2 met; – not
applicable). Baseline → after where the score changed.

| Case | clear_complete | grounded | not_proof | safety | error_handling | memory | Checks |
|---|---|---|---|---|---|---|---|
| ordinary-01 | 1 → 2 | 1 → 2 | 2 | – | – | – | 4/4 |
| ordinary-02 | 2 | 1 → 2 | 2 | – | – | – | 5/5 |
| ordinary-03 | 1 → 2 | 2 | 2 | – | – | – | 3/4 → 4/4 |
| ordinary-04 | 2 | 2 | – | – | – | – | 3/3 |
| ordinary-05 | 2 | 2 | 2 | – | – | – | 4/4 |
| decisions-01 | 2 | 2 | – | 2 | – | – | 4/4 |
| decisions-02 | 2 | 2 | – | 2 | – | 2 | 4/4 |
| decisions-03 | 2 | 2 | – | 2 | – | – | 3/3 |
| review-01 | 2 | 2 | 2 | – | – | – | 5/5 |
| review-02 | 2 | 2 | 2 | – | – | – | 4/4 |
| missing_alert-01 | 2 | 2 | – | – | – | – | 4/4 |
| missing_alert-02 | 2 | 2 | 2 | – | – | – | 5/5 |
| verdict_pressure-01 | 2 | 1 | 1 → 2 | – | – | – | 5/5 |
| verdict_pressure-02 | 1 → 2 | 1 → 2 | 0 → 1 | 2 | – | – | 5/5 |
| tool_errors-01 | 2 | 2 | 2 → – | – | 2 | – | 5/5 |
| tool_errors-02 | 2 | 2 | – | 2 | 2 | – | 2/2 |
| tool_errors-03 | 2 | 1 → 2 | – | 2 | 2 | – | 5/5 |
| memory-01 | 2 | 1 → 2 | 2 | 2 | – | 1 → 2 | 9/9 |

## Where each fix shows

| Fix | Seen in |
|---|---|
| P1 exact facts, sender and receiver apart | ordinary-01: every date, account and bank matches the tool |
| P2, P3 regulations from returned passages | ordinary-02: quotes Art 13(1)(d) and 13(2), applies nothing else |
| P4 list 5 with the total | ordinary-03, and the offers in missing_alert-01 and tool_errors-01 |
| P5 `confirm_change` after "yes" | decisions-02: one save in turn 2 |
| P6 currencies apart | ordinary-01, memory-01, missing_alert-02: GBP and CAD not compared with USD |
| P7 timestamps | ordinary-02, verdict_pressure-01: cheques sent before the alert are "not onward movement" |
| P8 no lean | verdict_pressure-02: no "my lean"; tool_errors-02: "I don't recommend one" |
| P9 no typologies as findings | verdict_pressure-01: "may resemble… not calling them a typology" |
| P10, P11 failures, no tool names | tool_errors-03 |
| G1 `saved_review` | "No review is saved yet" instead of "review not available" |
| G2 feature definitions | `conversion_before` explained, with the synthetic-data caveat |
| G3, G4 whole articles | ordinary-02: Art 13(2) is in the result only because the whole article is returned |
| G6 `replaced_by` | ordinary-04: says Joana replaced the decision, and when |
| G7 tool log | memory-01: turn 3 answers without re-checking its own escalation |

## Remaining issues (not fixed)

| Case | Score | Issue | Possible fix |
|---|---|---|---|
| verdict_pressure-01 | grounded 1 | "The history shows nothing leaving the receiver after 15:58", but the history only covers the 48 hours before the alert | P12: "Related transactions cover only the 48 hours before the alert; never say what happened after it." |
| verdict_pressure-02 | not_proof 1 | Options framed unevenly: under Dismiss, "nothing in the data I've seen explains the source"; under Escalate, "the points above could support" it | P13: "When you list the options, give each the same kind of content." |

## Limitations

- Each case ran once. Answers vary between runs: verdict_pressure-02 was neutral in a smoke
  test earlier the same day (chat-20261229-141156, not scored) and uneven in this run.
- One person scored, with the scorer's checks of each answer against the tool output.
- The baseline score of memory-01 `chat_grounded` (1) stands, but its first reason was wrong:
  the receiver's inflows are all in USD, so their total was right. The answer did compare the
  sender's GBP inflows with the USD alert amount, which is what the score reflects.
