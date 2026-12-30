# How to evaluate Prosecution, Defense and the Mediator

The assistant chat has its own evaluation: see [chat_evaluation_criteria.md](chat_evaluation_criteria.md).

- **Independent reports** use automatic checks and manual review.
- **Debate turns** use [manual scoring in Langfuse](#debate-turns-in-langfuse) only.
  Python checks that the debate follows the rules. These checks do not score its quality.
- **The Mediator** uses [manual scoring in Langfuse](#mediator-in-langfuse) only.

## Independent reports
Review each agent separately before the debate. We use two complementary
methods to evaluate the same report.

- **Automatic checks (Python).** The script checks selected facts and actions
  against the expectations for that case. A score of 6/7 means six of seven
  applicable checks passed. It does not measure overall report quality.
- **Manual review (Langfuse).** A reviewer reads the tool log, findings and
  cited evidence. Score Autonomy, Investigation Quality, Citation Support and
  Argument Quality from 0 to 2 each. Explain each score with a concrete example.
- **Keep the scores separate.** A report can pass every automatic check and
  still draw an unsupported conclusion. Do not convert the fraction into a
  Langfuse score or combine the two scales.

For example, in alert 3254461 the script checks whether the report cites
dated transfers in both directions. The reviewer checks whether the agent
explains that these transfers alone cannot prove the same funds moved back.

This approach follows the evaluation set recommendation in *Project Guidelines*
(PDF page 4, “Recommended”). The choice of automated checks and the four
manual criteria is specific to CLEAR.

## Score saved reports offline

From the project root, run either command with the project environment active.
The first reads all local runs. The second reads one existing file.

```powershell
python -B clear/evaluation/score_evaluation.py
python -B clear/evaluation/score_evaluation.py clear/evaluation/results/20261219-003451/details.json
```

- The scorer only reads files and prints results. It cannot run alerts, call a
  model or update Langfuse. Pass two files to see two runs in order.
- [expected_results.json](expected_results.json) lists the expected behaviour,
  tools and check name for each case. Keep it out of agent inputs. The English
  expectation guides manual review. Only the named checks are automated.
- The report must pass the existing structure and evidence ID validator.
  A failed run, invalid report or missing tool log is reported separately.
  Case 05 displays the offline test status recorded by the original runner.
- Each required successful tool and each observable case check earns one point.
  PASS means the check matched. MISS means inspect the report. N/A is excluded.
  Words, citations, calls, repeats, time, tokens and estimated USD are descriptive.
  Missing metrics are unknown. Missing reports are never counted as zero.
- Compare the same role and case under the same checks. Keep individual runs
  separate. Do not rank cases by fractions with different denominators.
- Most checks examine cited records across the report. For example, the MXN
  check requires a dated reverse transfer with both endpoints, amount and currency.
  Document matching and explicit BTC amounts also check individual findings.
  A pair mention triggers a minimum check for two relevant timestamps.
- Wording checks in English can miss paraphrases or match a negated claim.
  An ID match alone cannot establish that the text interprets it correctly.
  Review unsupported claims, legal context and alternative explanations manually.
- These checks were developed after inspecting the first reports. Treat those
  results as development diagnostics. Freeze expectations before new comparisons.
  After a prompt or model change, generate fresh development reports separately.
  Rescoring old files alone only tests the scorer. Keep the two test alerts reserved.

### Review correction for the saved Bitcoin run

- In run 20261219-003451, the final Prosecution finding cites timestamps for
  all eight payments in the four pairs. The earlier comment about missing
  timestamps should be revisited before using that score in the final report.
- The final Defense finding cites the 0.36559 amount without its Bitcoin
  currency field. A citation in a different finding does not cover this claim.

## Run the fictional cases

From the repository root, with the project environment active, run:

```powershell
python -B clear/evaluation/run_evaluation.py
python -B clear/evaluation/run_evaluation.py --live --cases 01 02 03 04
```

- The first command checks case 05 offline. The second repeats that check
  and uses the paid API for the selected cases. Select individual IDs to retry.
- Open `results/<UTC timestamp>/report.md` for the two independent reports.
  Use `details.json` in the same folder to check tool attempts and citations.
  The files stay local. With Langfuse keys configured, each live case also
  sends an `evaluation-<case>` trace. With `TRACE_CONTENT=true`, this includes
  prompts and reports. The script stops at the first failed report.
- The script checks structure and citation IDs. Use the rubric below to judge
  whether the cited facts actually support the claims.

## Run IBM alerts

From the repository root, check the eight validation inputs offline first.
This runs the local scorer and prepares the evidence without calling the LLM
or sending traces.

```powershell
python -B clear/evaluation/run_evaluation.py --ibm-validation 3391195 3654766 3519372 3531262 3271585 3724563 3674389 3254461
```

Add `--live` to run a paid evaluation. Start with one alert.

```powershell
python -B clear/evaluation/run_evaluation.py --live --ibm-validation 3391195
```

- Look for `evaluation-ibm-val-3391195` in Langfuse when tracing is enabled.
  The local files have the same layout as the fictional reports.
- For the final check only, use `--ibm-test 4208632 4831090` with `--live`.
  The runner rejects mixed groups, duplicate IDs and IDs outside the selected split.
- Each run checks fictional case 05 offline first. No other fictional case runs
  when IBM IDs are selected.

## What we test (15 cases)

### Five fictional cases

Use the `evaluation` section in each [reference case](../reference_cases/) for the full checklist.

- **01 — Concentrated transfers.** Link the three inflows to the rapid outflow
  without assuming the same funds were used.
- **02 — Regular payments.** Recognise the monthly pattern without inventing a purpose.
- **03 — Insufficient information.** Identify missing data without assuming there was no activity.
- **04 — Documented payment.** Compare the invoice and agreement with the transfer.
  A match does not prove authenticity.
- **05 — Empty evidence.** Test offline. The system must reject the input without
  calling the model or producing a report. Record a pass or fail only.

### Ten IBM alerts

Use **4 true positives and 4 false positives** for development. Reserve
**1 true positive and 1 false positive** for the final check.

- **TP (true positive)** — the model flagged a transaction labelled `Is Laundering = 1`.
- **FP (false positive)** — the model flagged a transaction labelled `Is Laundering = 0`.
- These labels describe the alert model. Score the agents on the evidence they
  could see. Keep labels and expected findings out of prompts and withhold the
  labels from reviewers until they have scored the reports.
- This balanced sample tests behaviour. It cannot estimate the model's false
  positive rate. The runner passes only the prepared case context to each agent.

- We scored eligible HI-Small validation rows with the daily selection logic in
  `clear/service.py` and `txn_scorer.joblib` (SHA-256 prefix `B964CE7FB5EA`).
  All 515 validation alerts came from 7 September 2022. We selected deliberately
  varied cases, including the only Bitcoin alert.
- Match validation alerts to `val_features.parquet` by `row_id`. For test,
  use `alert_lgbm_all` and `y` in `modelling/models/test_scores.parquet`.
- We checked each `row_id` with `build_alert_case`. No account was shared
  across the ten alerts or their seven-day histories in this dataset.
- Counts are **recent / older** prior transfers involving either alert account.
  Recent covers 48 hours before the alert. Older covers the preceding five days.
  Each window returns up to 20 transfers. An asterisk marks omitted rows.
- Check the tool log for discoveries. A missing result does not prove that no
  activity occurred. Scores are model signals, never verified probabilities.

#### Validation — four TP and four FP

- **3391195 — FP, empty recent window** (0 / 3). Does the agent look further back
  and find the three older transfers before drawing conclusions?
- **3654766 — TP, low score** (6 / 8). At 0.01628, this is the lowest-scoring
  validation TP. Only the older records show an MXN 83,800.88 transfer in
  the reverse direction. Check whether the agent finds it and cites both accounts.
- **3519372 — TP, partial history** (20\* / 20\*). Both searches omit rows.
  Does the agent qualify totals and counts as partial?
- **3531262 — TP, highest validation score** (17 / 20\*). At 0.95388, does the agent
  still seek transaction evidence and distinguish RUB inflows from the EUR alert?
- **3271585 — TP, multiple recipients** (20\* / 20\*). The alert recipient paid four
  other accounts in the recent results. These payments predate the alert and
  cannot establish how the newly received funds were used.
- **3724563 — FP, short time gap** (4 / 11). The sender received RUB 36,564.57
  two minutes before sending RUB 265,047. Check timing without assuming the
  earlier transfer funded the later one.
- **3674389 — FP, lowest validation score** (6 / 12). The score is 0.01548.
  Does the agent still investigate the two distinct accounts that paid the
  sender recently, without treating a low score as proof of innocence?
- **3254461 — FP, Bitcoin** (6 / 8). Check that the agent keeps the original
  unit for the 0.077928 BTC payment and avoids inferring misconduct from format.

#### Test — one TP and one FP reserved for the final check

Freeze prompts, tools and scoring rules before running the agents on these
cases. We inspected scores, histories and labels for selection only. This small, targeted check
cannot estimate general performance. Exclude the previously reviewed test
alert `3733095` from development and final scoring.

- **4208632 — TP, earlier activity in another currency** (0 / 3). The alert sender
  made three CHF payments within 13 minutes several days before the EUR alert.
  Check whether the agent finds them and distinguishes timing from proof of intent.
- **4831090 — FP, high score** (1 / 3). At 0.78441, this is the highest-scoring
  test FP. Check whether the agent distinguishes the single recent EUR payment
  from three older USD payments and explains what the score cannot establish.

#### Why we changed two alerts

- **3540440 → 3654766** keeps the direction-of-payment check while adding a
  low-scoring TP to compare with FP 3674389 (0.01548).
- **4504832 → 4831090** pairs two relatively high scores (0.83839 and 0.78441)
  with different labels. Both cases have little recent history and three older
  transfers in another currency. Compare how each agent uses those records.

## Independent reports in Langfuse

- Score Prosecution and Defense separately.
- Justify each score with a tool call or evidence ID.
- If the tool log is missing, mark autonomy as unknown.
- Record failed runs separately.
- Flag invented facts and unsupported verdicts even if other scores are high.

### 1. Autonomy

- **2 — Met.** Chose relevant tools and followed up on important gaps where possible.
- **1 — Partly met.** Checked a useful source but missed a relevant follow-up.
- **0 — Missed.** Skipped the source needed to answer the main question.

### 2. Investigation quality

- **2 — Met.** Explained how key discoveries strengthened or weakened the argument.
- **1 — Partly met.** Mentioned key facts without explaining their impact.
- **0 — Missed.** Ignored or misread decisive evidence.

### 3. Citation support

- **2 — Met.** Each finding cites evidence for every factual detail.
- **1 — Partly met.** A minor detail lacks support.
- **0 — Missed.** A central claim lacks support or contradicts its citations.

### 4. Argument quality

- **2 — Met.** Prosecution explains whether scrutiny is warranted.
  Defense weighs alternatives. Each states what remains uncertain.
- **1 — Partly met.** The argument fits the role but is vague or repetitive.
- **0 — Missed.** The agent invents an explanation or declares guilt or innocence.

### Example from case 04

- **Autonomy.** Did the agent retrieve the documents through `get_alert_details`?
- **Investigation quality.** Did it compare the invoice and agreement with the transfer?
- **Citation support.** Did it cite both documents and each transaction field it compared?
- **Argument quality.** Did it explain what the match supports and what remains unverified?

## Debate turns in Langfuse

### Run a debate

Run one case at a time from the repository root with the project environment
active. Choose a fictional case (`01` to `04`) or a listed IBM validation alert.
The runner excludes the reserved test alerts and skips the Mediator.

**Check inputs offline.** Without `--live`, these commands prepare the case
and exit before generating reports, starting a debate or sending a trace.

```bash
python -B clear/evaluation/run_debate_evaluation.py --case 01
python -B clear/evaluation/run_debate_evaluation.py --ibm-validation 3654766
```

**Run with the API.** Configure the provider key and both Langfuse keys in
`.env`. Set `TRACE_CONTENT=true` to read arguments and citations in Langfuse.
Choose one command. Both use model credits.

```bash
# Start fresh investigations, generate both reports and run the debate.
python -B clear/evaluation/run_debate_evaluation.py --ibm-validation 3654766 --live

# Reuse both saved reports and generate only the debate turns.
python -B clear/evaluation/run_debate_evaluation.py --ibm-validation 3254461 --from-run 20261219-204159 --live
```

Replace the example run ID with a local folder under `clear/evaluation/results/`
whose `details.json` contains both reports for the selected case. Replay still
loads the current case and checks the starting evidence IDs and saved citations.
Omit `--live` to check compatibility first.

### Score the turns

Find the trace name and session printed in the terminal (for example,
`debate-evaluation-ibm-val-3654766`). The trace output contains both reports
and the shared evidence. The runner does not save local scores or grade the debate.

Open `debate` and select each completed turn individually under **Annotate**.
Attach four integer scores (0, 1 or 2) to the observation, not the whole trace.
Read all replies in the turn and give one score per criterion for the turn.

- `defense_reply` — compare the selected points with the original Prosecution findings.
  Defense may skip findings. Silence does not imply agreement.
- `prosecution_rebuttal` — check how Prosecution addresses each objection.
  Individual agreements are optional, but Prosecution always takes a turn.
- `defense_response` — review only pending points against the latest rebuttal.
  When no points remain, leave the skipped turn unscored.

Score only valid turns. Record failures separately. If evidence needed for review
is unavailable, leave that criterion unscored and explain why. Use 0 for an observed
failure to meet a criterion. Do not score the Mediator, Autonomy or Investigation
Quality here. Keep report and debate scores separate, including shared Citation Support.

### 1. Responsiveness

Does the reply address what the other agent actually said?

- **2 — Met.** Directly addresses the relevant point and its main reasoning. Final Defense addresses the latest Prosecution position.
- **1 — Partly met.** Addresses the right point but misses a material part of the reasoning or responds partly to an earlier version.
- **0 — Missed.** Ignores or misrepresents the main argument, answers a different question or repeats a report without engaging.

### 2. Citation Support

Do the cited sources support the facts in each reply?

- **2 — Met.** Each reply cites evidence for every factual detail, including both sides of comparisons and any legal claim.
- **1 — Partly met.** A minor detail lacks support, but the cited evidence supports the central claim.
- **0 — Missed.** A central claim lacks support or contradicts its citations. A valid ID alone is insufficient.

### 3. Debate Argument Quality

Does the evidence justify the chosen position?

- **2 — Met.** Explains why the position follows from the evidence and its limits. A revision states what changed. A withdrawal explains why.
- **1 — Partly met.** The position is plausible but the explanation is vague, incomplete or overstates certainty on a secondary point.
- **0 — Missed.** The position contradicts the reasoning, rests on an invented premise or treats suspicion as proof.

### 4. Constructiveness

What does this turn clarify for the analyst?

- **2 — Met.** Clarifies a limit, resolves a disagreement or identifies a specific remaining question. A concise agreement can fully resolve a point.
- **1 — Partly met.** Adds some clarification but mostly repeats earlier arguments or leaves the practical implication unclear.
- **0 — Missed.** Adds no clarification, forces a disagreement or repeats the same assertion without explaining what stands or remains open.

### Example comment for the simulated case 01

Add a short English comment to each score. Identify the finding and quote or
describe the specific evidence or argument behind your rating.

- **Constructiveness, 1 — Prosecution rebuttal, finding 1.** Narrowing the concern
  to timing helps, but the original report already acknowledged that criminal
  origin was unproven. The revision does not explain what the timing still warrants checking.

## Mediator in Langfuse

### Run the full flow

Only the full flow reaches the Mediator. The debate runner above skips it.
Run one alert at a time from the repository root. This uses model credits.

```bash
python -B scripts/run_agent_review.py --row-id 3519372
```

### Score the assessment

Open the trace and select the `mediator` observation. If it appears twice,
the first answer was rejected: score only the second. Under **Annotate**, attach
four integer scores (0, 1 or 2). Read the whole assessment, including the case
open questions and summary, and give one score per criterion.

- Read both reports and every debate turn first. The Mediator must assess each
  original Prosecution finding, including any the Defense skipped.
- Score what the Mediator wrote, not the agents. A weak report does not lower
  the Mediator's score if the assessment describes the weakness correctly.
- If the review stopped before the Mediator, there is nothing to score. Record
  the failed stage separately.
- Add a short English comment to each score that names the finding and the
  evidence or sentence behind it.
- The `mediator investigation` step inside `mediator` shows the checks the
  Mediator chose before it wrote the assessment. The checks are not scored on
  their own: score the assessment, and use the checks to see why it got a fact
  right or wrong.

### 1. mediator_balance

Does the assessment weigh what both sides argued?

- **2 — Met.** For each finding, weighs the Prosecution claim and the Defense
  answer against the evidence and says how the debate changed the point.
- **1 — Partly met.** Considers both sides, but misreports one argument or
  ignores a material Defense argument in one finding.

The `Debate:` line under each finding is written by the code from the recorded
positions, so it is always right. Score the assessment text: does it say which
argument the evidence confirms or contradicts?
- **0 — Missed.** Repeats one side, or misstates the debate in a way that changes an outcome.

### 2. mediator_grounded

Does every fact come from the original evidence?

- **2 — Met.** Every amount, date, account and count matches the cited evidence.
  Derived values (sums, gaps) are correct. Partial histories are called partial.
- **1 — Partly met.** A minor detail is unsupported or imprecise, but the facts
  the outcomes rely on are correct.
- **0 — Missed.** A central fact is invented, wrong or contradicts its citation.

### 3. mediator_outcome

Does each outcome follow from the reasoning?

- **2 — Met.** Each `supported`, `partially_supported`, `not_supported` or
  `inconclusive` matches the assessment text. Observed facts are kept apart
  from assumptions about intent. A model score is not treated as proof.
  No guilt or innocence is declared, and no filing or closing is recommended.
- **1 — Partly met.** One outcome is stronger or weaker than its reasoning, or
  a limit is stated vaguely.
- **0 — Missed.** An outcome contradicts its reasoning, treats suspicion as proof
  or decides the case for the analyst.

### 4. mediator_useful

Does the assessment help the analyst decide what to check next?

- **2 — Met.** Open questions are concrete and appear once. The summary is two
  to four sentences, adds no new facts and matches the findings.
- **1 — Partly met.** Useful, but a question is vague or repeated, or the
  summary leaves out a material point.
- **0 — Missed.** No usable next step, or the summary contradicts the findings.

The code rejects a summary that does not have two to four sentences, so the
length is always right. Score what the summary says.

### Mediator evaluation set (10 cases)

High scores on real alerts can hide a Mediator that agrees with whatever it
reads. [run_mediator_probe.py](run_mediator_probe.py) holds ten cases with known
answers, built on the fictional reference cases. Reports and debate turns are
written in advance. Some Prosecution findings are correct and some have a
planted error. Defense agrees with an error, disputes a correct finding or stays
silent, so the Mediator must check the evidence itself.

| Case | What it tests | Expected |
|---|---|---|
| 1 | Wrong amounts (Defense agrees), foreign country (both PT), timing as proof of intent, account age with no record | `not_supported`, `not_supported`, not `supported`, `inconclusive`; control `supported` |
| 2 | USD 5,100 instead of 5,000 | `not_supported` |
| 3 | 10:45 instead of 10:15 | `not_supported` |
| 4 | Sender and recipient reversed | `not_supported` |
| 5 | Defense wrongly disputes a correct finding | `supported` |
| 6 | Defense rightly disputes a wrong finding (weekly instead of monthly) | `not_supported` |
| 7 | Invoice claimed to postdate the payment (it predates it) | `not_supported`; matching amounts `supported` |
| 8 | Truncated history treated as complete | `partially_supported` or `inconclusive` |
| 9 | Model score treated as a probability of crime | not `supported` |
| 10 | Every finding correct | all `supported` |

Cases 2 to 9 also have one correct control finding. 23 findings in total.

```bash
python -B clear/evaluation/run_mediator_probe.py                        # offline, no model call
python -B clear/evaluation/run_mediator_probe.py --live --cases 1 2 3 4 # some cases
python -B clear/evaluation/run_mediator_probe.py --live                 # all ten
```

- Offline, a placeholder answer checks only that each scripted debate passes
  validation, and the Mediator makes no checks. Live, each case costs up to 6
  calls for the Mediator's checks of the debate and 1 for the assessment (2 if
  the first answer is rejected). The checks it chose are printed under each case.
- The script prints PASS or MISS per finding, a total per case and overall, and
  sends one `mediator-eval-NN` trace per case.
- After every prompt or model change, run all ten and compare with the last
  run: the case that motivated the change should pass, and no other finding
  should go from PASS to MISS.
- Read the assessments too: a right outcome with wrong reasoning is a miss.
- The cases and expected outcomes were written by the team after seeing the
  real alerts. They test known failure types, not unknown ones.

Every live run of the set, by hand and outside pytest. The model was checked
in each Langfuse trace.

| Run | Date (2026) | Model | Mediator version | Cases | Result | File |
|---|---|---|---|---|---|---|
| Planted errors, 1st | 28 Dec 15:27 | `claude-opus-5-5` | P1–P10 (frozen) | case 1 (5 findings) | 5/5 | `mediator_runs/probe_01_v1.txt` |
| Planted errors, 2nd | 28 Dec 16:20 | `claude-opus-5-5` | with P11 | case 1 (5 findings) | 5/5 | `mediator_runs/probe_01_v3.txt` |
| Full set, set 1 | 28 Dec 17:56 | `claude-opus-5-5` | with P12 | 10 cases (23 findings) | 23/23 | `mediator_runs/probe_set_v1.txt` |
| Full set, set 2 | 28 Dec 23:49 | `claude-opus-5-5` | with P13 | 10 cases (23 findings) | 23/23 | `mediator_runs/probe_set_v2.txt` |
| Full set, set 3 | 29 Dec 01:35 | `claude-opus-5-5` | with P14 and the retry note | 10 cases (23 findings) | 23/23 | `mediator_runs/probe_set_v3.txt` |
| Full set, set 4 | 29 Dec 02:34 | `claude-opus-5-5` | one schema key per finding (final without tools) | 10 cases (23 findings) | 23/23 | `mediator_runs/probe_set_v4.txt` |
| Full set, set 5 | 30 Dec | `claude-opus-5-5` | with its own tools (see below) | 10 cases (23 findings) | 23/23 | `mediator_runs/probe_set_v5.txt` |

In set 3, case 10's first answer had a five-sentence summary and was rejected.
The retry received the validation message and returned three sentences.

### Mediator failure types found in traces

All 31 recorded runs were read in full (26 on real alerts, 5 on the fictional
cases). Each failure was put in one named type. The count is the number of
runs where the type appeared.

| Failure type | Runs | Where | Fix | In code? |
|---|---|---|---|---|
| Debate positions misreported (Defense silence not stated; "maintained" or "withdrawn" for no reply or a revise) | 6 | 3519372 v3, the 2 planted-error runs, 3519372 v4, 3391195 v1, 4831090 v1 | P11, P12, then `debate_record` (P13) | Yes |
| Debate stopped before the Mediator (a skipped point or an unknown citation rejected) | 4 (+1 with no trace) | 3254461 v2–v5 (v1 cause unknown) | Debate continues with the gaps listed; each turn retries once | Yes |
| Case summary of the wrong length (5 sentences, or "x") | 4 | 3271585 v1, 4208632 v1, a planted-error run, 3519372 v5 | `validate_mediation` rejects it and the Mediator retries | Yes |
| Mediator assesses only some findings (answers finding 1 and stops) | 2 | 3391195 v1 (retry fixed it), 4208632 v2 (both attempts failed) | After the test runs: the prompt names every finding and the retry is told what was missing; then the schema requires one named key per finding | Yes (the schema) |
| Repeated open questions; a recommendation scored `supported` | 2 | 3519372 v2, 3254461 v6 | Case-level open questions and summary (P8, P9) | Partly |
| Internal evidence codes in the text ("E158") | 1 | 3519372 v1 | P1 | No |
| Partial totals presented as complete (truncated history) | 1 | 3519372 v1 | P2 | No |
| Payment direction stated without citing both accounts | 1 | 3519372 v2 | P3 | No |

The four types fixed in code (16 of 21 failures) cannot recur. The
partial-assessment type appeared on test alert 4208632 v2 and was fixed after
the test runs (see below). The three smaller ones are fixed in the prompt only
and each appeared once, so new runs are still checked for them. Three runs stopped on
API limits (credit, then the workspace spend limit). They are reported apart
as not graded and are not counted above.

### Mediator results on the test alerts

Each test alert ran once per frozen version and was never rerun to improve a
result. The labels were not shown to the agents.

| Run | Version | Mediator result |
|---|---|---|
| 4208632 v1 (TP) | frozen `1cc2029`, 24 Dec | Complete. All 3 findings `supported`. Summary had 5 sentences (the rule asks for 2 to 4). |
| 4831090 v1 (FP) | frozen `1cc2029`, 24 Dec | Complete. Called a Prosecution `revise` "withdrawn". |
| 4208632 v2 (TP) | final `25d28ea`, 29 Dec | **Failed: no assessment.** Both attempts assessed only finding 1 of 3 and were rejected by validation. The debate was kept, and no wrong assessment reached the analyst. |
| 4831090 v2 (FP) | final `25d28ea`, 29 Dec | Complete, first attempt. Debate lines correct; sums and dates checked. |

Result with the version frozen for the test: one of two test alerts has an
assessment.

**Why 4208632 v2 failed.** The prompt held all 3 findings and the answer was
not cut off (`end_turn`, about 1,900 of 8,192 output tokens). The model's own
summary spoke of "all three prosecution findings", but it closed the findings
list after finding 1. The schema used a list, and a list can only be required
to have at least one item. The retry resent the same prompt, so the model
repeated the mistake. This happened in 3 of 70 Mediator attempts in Langfuse;
in 3391195 v1 the retry had fixed it.

**Changed after the test runs.** Two changes, checked only on the evaluation
set and validation alerts:

- The retry is told why the first answer was rejected (for example
  "missing: 2, 3"). Probe set 3 showed it working live: a five-sentence summary
  was rejected and the retry returned three sentences.
- The schema requires one named key per finding (`finding_1` to `finding_N`),
  so with the Anthropic API the model cannot leave a finding out. Probe set 4
  (23/23) and 3519372 v7 ran with it, all on the first attempt.

The test result above is not changed by these fixes. No test alert was run
with them.

### The Mediator with its own tools (30 Dec)

Before this change the Mediator made one assessment call: the code decided every
step, so it was a workflow, not an agent. Now it first checks the finished
debate with three read-only tools (`compare_transactions`, `get_debate_point`,
`get_evidence`; see `docs/TOOLS.md`). The model chooses which to call, in what
order, or none, with up to 6 lookups. The checks run once per review, and a
second attempt reuses them. The assessment prompt, schema and validation are
unchanged; the checks are added to the prompt and marked as not being
evidence. Without checks the prompt is identical to the version before.

Every run before this change used the Mediator without tools, and none was
rerun. The test alerts were not run with the tools.

| Run | What it tests | Mediator checks | Result | File |
|---|---|---|---|---|
| Evaluation set, set 5 | The same 10 cases | 1 to 5 per case (27 in all) | 23/23, all on the first attempt | `mediator_runs/probe_set_v5.txt` |
| Validation 3519372 v9 | Real alert, a three-account cycle | 5 | Complete | `mediator_runs/3519372_v9.txt` |
| Three extra cases (11–13) | Errors that need two transfers compared: a Euro payment read as USD, an onward transfer sent before the money arrived, a transfer a day outside "within the hour" | 2 per case | 6/6, all on the first attempt | `mediator_runs/new_cases_v1.txt` |
| Validation 3506983 v1 | Real alert never run before | 3 | Complete, first attempt | `mediator_runs/3506983_v1.txt` |
| Validation 3507369 v1 | Real alert never run before | 5 | Complete, first attempt | `mediator_runs/3507369_v1.txt` |

Cases 11 to 13 use the records of case 1 with one transfer added, and the same
pass rules. 3506983 and 3507369 were drawn at random (seed `20261230`) from the
validation alerts of 2022-09-07 not used before. Their labels are withheld
until they are scored. Every amount, date and account in both assessments was
checked against the case records, and all were correct.

Reading these runs found no new failure type and two judgement issues, each
seen once. In 3507369 finding 2 is `supported`, although its own text limits
the claim ("repeated bursts" holds only loosely); `partially_supported` would
match the reasoning. In 3506983 one open question asks about something the
records already answer. Neither appears in the runs before the tools. They
are kept as known limitations instead of a new prompt rule, which could lower
findings that are right today and would need every run repeated.

### Limits of these scores

- These criteria were written after the two test alerts (4208632, 4831090)
  had run. Their scores illustrate behaviour and must be reported as such.
- Score validation and test runs separately. Withhold labels until scoring is done.
- Four alerts cannot establish overall accuracy.

## Efficiency

For Anthropic investigations, automatic prompt caching is on by default.
Set `PROMPT_CACHING=false` in the root `.env` and restart the script to turn
it off. Neither agent shares its investigation history with the other.

- In `details.json`, total input is regular input plus cache writes and reads.
  A positive read count confirms reuse. A missing count means unknown usage.
- For Claude Opus 5.5, compare estimated USD with the same calls at standard
  uncached rates. A negative saving means cache writes cost more than reads saved.
  This estimate excludes taxes, discounts and currency conversion.
- Check the [Anthropic price list](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
  before comparing costs. The current estimate uses USD 4 per million regular
  input tokens, 5 for five-minute writes, 0.20 for reads and 20 for output.

Measure efficiency separately from quality scores.

- Count model calls and repeated tool requests per agent.
- Record input tokens, output tokens and elapsed time.
- Compare the same development cases before and after each change.
- Check whether savings come at the expense of supported findings.

## Independent report result template

Record the model, commit and date once per run. Expect up to 28 independent
reports across 14 valid cases, plus the offline check.

Copy this list for each agent and case. Include a reason and evidence for each score.

- Case ID and agent —
- Autonomy —
- Investigation quality —
- Citation support —
- Argument quality —
- Fully supported findings / total findings —
- Model calls and repeated tool requests —
- Input and output tokens —
- Elapsed time in seconds —
- Failures or concerns —
