# Prosecution and defense investigations

Each reviewer starts with the alert fields and selection flag. The model chooses
which [read-only tools](../docs/TOOLS.md#investigation-tools) to call and when
to stop. Each reviewer has its own conversation, lookup cache and evidence list.
Tool results come from the case, the local legal corpus or the two original
accounts. A reviewer can only cite facts actually supplied to that reviewer.

The existing draft and revision calls use the selected facts. After both reports,
the original evidence and any newly retrieved facts are combined by ID.
All debate turns and the mediator receive that combined case. Access it through
`review_case(...).context`, `run_mediated_debate(...).debate.context` or
`review_alert(...).debate.context`. IDs prove traceability, not factual support.

The service runs a mediated debate by default. Use `mediate=False` for two
independent investigations only. A successful live investigation uses up to
six model calls per role before drafting, including the closing response.
Two drafts and two edits bring the maximum to 16. Two or three debate turns and
one mediation follow, and each of them may be asked a second time (see below), so
the maximum is 24. Chat calls and SDK retries are separate.

Offline scripts that inject a two-argument `text_generator` keep the original
fixed-packet workflow and do not call investigation providers. To test the
actual loop offline, see `tests/test_investigation.py`, which simulates provider
responses and exercises the real tool dispatcher.

## Two-round debate (B2)

After the independent reports, each turn receives all shared evidence, including
facts neither report cited. No turn can call investigation tools.

1. **Defense reply** receives both reports and selects relevant Prosecution
   findings. It can agree, qualify or disagree. Silence never implies agreement.
2. **Prosecution rebuttal** always follows a valid reply, even after agreement.
   It sees only the selected findings and their replies. It is asked to answer
   every objection and may respond to agreements. Each turn has at least one entry.
3. **Final Defense response** belongs to round two. It sees only pending
   findings with their original claim, reply and rebuttal. One call covers
   all pending points. The orchestrator decides which ones need a response.

A skipped point does not stop the debate; a wrong one does. If the rebuttal
skips an objection, or the final response skips a pending finding, the valid
turns are kept and the mediator is told which points had no reply. Silence is
never read as agreement or concession. Replies to unknown or closed findings,
repeated findings and unknown evidence IDs are still rejected.

| Prosecution | Defense agreed | Defense qualified or disagreed |
|---|---|---|
| Maintain | Close | Respond |
| Revise | Respond | Respond |
| Withdraw | Close | Close |

Each entry keeps the original one-based `prosecution_finding`, a role-specific
`position`, a short `claim` (aim for 30-70 words) and `evidence_ids`.
A turn can address each finding at most once.

`run_debate()` preserves both reports and returns `defense_reply`,
`prosecution_rebuttal` and `defense_response` on `DebateResult`.
Absent turns are `None`. Both successful paths complete two rounds.

- `no_pending_objections` skips only the final Defense response.
- `max_rounds_reached` means Defense completed its final response.
- `error` preserves validated turns, `failed_stage` and `rounds_completed`.
  Automatic mediation is skipped. Initial report failures still propagate separately.

A rejected or failed turn is asked once more with the same prompt. In validation
run 3254461 v5 one made-up evidence key out of 65 rejected the defense reply and
stopped the debate. The mediator also gets a second attempt, but if validation
rejected its first answer, the retry prompt ends with that validation message
(for example "missing: 2, 3") and names every finding to assess. In test run
4208632 v2 the same prompt, sent twice, assessed only finding 1 of 3 both times.
The rejected answer itself is never sent back, and `error` means both attempts
failed. Each
attempt is its own step in the trace, with its number and, if rejected, the
exact validation message.

`run_mediated_debate()` adds one assessment call after a successful debate.
The mediator receives all turns and both reports. It assesses every original
Prosecution finding, including withdrawn and undiscussed points.

The mediator uses only original case evidence to support factual statements.
It weighs both positions without deciding by majority or forcing agreement.
Each finding is labelled `supported`, `partially_supported`, `not_supported`
or `inconclusive`. `not_supported` means original evidence contradicts a
material part of the claim or disproves a required premise; it does not prove
the opposite. Missing or conflicting evidence is `inconclusive`, and that
outcome must name at least one open question. The mediator does not determine
guilt, innocence or whether an investigation should close.

When a finding is an overall assessment or recommendation, such as "further
review is warranted", the mediator rates only the facts and limitations it
relies on and says that the decision to act belongs to the analyst.

Each mediator finding has a `debate` sentence on how the debate treated it, for
example "Debate: Defense qualified it; Prosecution did not reply to the
objection." The code writes it from the recorded positions (`debate_record` in
`contracts.py`), not the model, so it cannot misreport them. When the model
wrote it, it called skipped points "maintained" (validation runs 3519372 v4 and
3391195). The model still says which argument the evidence confirms or
contradicts. Silence is not agreement, and a skipped objection is not a
concession.

The model answers findings as named keys, `finding_1` to `finding_N`, all
required by the JSON schema that `mediation_json_schema` builds for each case.
With a list, the schema can only require one item, and in test run 4208632 v2
the model closed the list after finding 1 of 3 on both attempts. Structured
output cannot leave out a required key, so every finding is assessed. The code
turns the keys back into the numbered list; scripted answers may still use the
list.

`MediatorResolution` also has case-level fields. `open_questions` holds the
questions that apply to the whole case (ownership, purpose of the transfers,
fuller history) once; a finding's own `open_questions` hold only questions
specific to it. `summary` is two to four sentences on the outcomes, with no
new facts (no amounts, dates or accounts) and no recommendation to file,
escalate or close. Both are required. Validation rejects a summary that does not have two to four
sentences (`summary_sentences` in `contracts.py`), and the mediator tries once
more: validation run 3519372 v5 returned "x" and run 3271585 five sentences.

The JSON schema and citation/target checks are in `contracts.py`; mediator
instructions and prompt construction are in `prompts.py`; parsing and model
generation are in `llm.py`; `mediator.py` connects them to the debate result.
Offline mediator tests use simulated responses and make no provider calls.

See [AGENT_PROJECT_STATUS.pdf](AGENT_PROJECT_STATUS.pdf) for the PDF snapshot
and [AGENT_PROJECT_STATUS.md](AGENT_PROJECT_STATUS.md) for the refreshed,
editable Markdown status report. Automated mediator tests use simulated
responses; they do not validate live model quality or production readiness.

## Simple reading guide

Read the flow as: facts -> first draft -> checks -> one edit -> checks -> final report.
A check of the format is not a check of whether the conclusion is true.
The two agents work separately; neither reads the other report.

The model creates alerts; prosecution and defense review the supplied evidence.
The [fictional reference cases](reference_cases/) let us develop this
flow while preprocessing changes. They do not prove production readiness.

## Current flow

1. `case_context.py` turns the supplied alert, related transactions and model
   output into individually identified evidence facts.
2. `orchestrator.py` starts each investigation from the same alert. Neither sees the
   other reviewer's report.
3. For each role, `llm.py` requests a draft and validates its shape and IDs.
4. The same model edits that draft once against the same evidence, using a
   separate editing instruction. The revision is validated and returned.

These four writing calls follow the evidence gathering described above.
This is editing within each independent review, not debate between agents.
There is no application-level retry or fallback to an unreviewed draft when
validation fails. Provider SDK transport retries are separate behavior.

`prompts.py` asks for material observations, supported calculations and account
links, followed by one qualified assessment and missing-information request.
The editing pass removes unsupported details and repeated analytical points.
It does not guarantee correctness: each factual detail still needs assessment
against the cited evidence. An existing ID is not proof of semantic support.

## Configuration and execution

Install dependencies with `python -m pip install -r agents/requirements.txt`. The project-root
`.env` holds configuration; never commit credentials. The evaluated Anthropic
configuration is:

```dotenv
PROVIDER=anthropic
MODEL=claude-opus-5-5
ANTHROPIC_MAX_TOKENS=8192
```

Set `ANTHROPIC_API_KEY` locally as well. `config.py` reads these settings.
If MODEL is omitted, the Anthropic code default remains `claude-haiku-5-5`.
Specify the evaluated model explicitly to reproduce that configuration.
Restart existing Python sessions after changing settings.

Anthropic receives the JSON schema from `contracts.py`. Shape constraints do
not verify claims. Responses stopped at the token limit are rejected before
parsing. The 8192-token cap is a maximum per call, not a target length or a
completion guarantee. Editing adds calls and may increase cost and latency;
this experiment does not measure costs. Google was not live-evaluated here.

When writing reports, the model cites short labels such as `E1` instead of
repeating long evidence IDs. Each label belongs to one evidence packet.
Python restores the original IDs before returning a report and rejects
unknown labels. All debate turns and the mediator use a shared packet, so
their prompts relabel earlier citations to match that packet. The underlying
facts and the IDs shown to the analyst stay unchanged.

From the repository root, run offline tests without API credentials:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s agents\tests -v
```

Tests cover context, contracts, independent and mediated orchestration, prompt
construction, revision validation and incomplete responses. They use simulated
text generation; passing them does not establish real-model report quality.

For a live synthetic review with independent prosecution and defense reports
(up to 16 provider calls):

```python
from agents.orchestrator import review_case
from agents.reference_cases import build_reference_context

result = review_case(build_reference_context("01_concentrated_transfers"))
print(result.prosecution)
print(result.defense)
```

The prepared-data service includes both debate rounds and the mediator assessment by
default (up to 24 provider calls). Use `mediate=False` to request only the two
independent reports:

```python
from agents.service import review_alert
from agents.store import make_store

store = make_store()  # MongoDB Atlas if MONGODB_URI is set, local files otherwise
result = review_alert(681848, store=store)
print(result.debate.prosecution)
print(result.debate.defense)
print(result.debate.defense_reply)
print(result.debate.prosecution_rebuttal)
print(result.debate.defense_response)
print(result.debate.stop_reason)
print(result.mediation)

independent_result = review_alert(681848, store=store, mediate=False)
```

The CLI also mediates by default. Add `--no-mediate` to skip the debate and
mediation. Mediator output is printed but is not saved automatically:

```bash
python aml/run_agent_review.py --row-id 681848
python aml/run_agent_review.py --row-id 681848 --no-mediate
```

For prepared data, `service.py` uses `aml/src/sample_modeling.py` and
`aml/models/txn_scorer.joblib`. It loads the selected alert's day from
`aml/serving/{train,val,test}_{features,meta}.parquet`, label-free copies of the
preprocessed files made by `scripts/export_serving_files.py`.
It keeps rows from their own date split with at least one seed account, matching
the modelling notebook's evaluation population. It then applies the weighted
daily alert rule, builds the context and starts review:

```python
from agents.service import review_alert

# Replace this example ID with an eligible alert from your prepared data.
from agents.store import make_store

result = review_alert(681848, store=make_store())
print(result.debate.prosecution)
print(result.debate.defense)
```

This prepared-data example requires compatible preprocessing/model artifacts;
its real-data path was not exercised by the synthetic report experiment.
Related history is retrieved by `agents/case_data.py` through the store
(`agents/store.py`: MongoDB Atlas when `MONGODB_URI` is set, otherwise the
subsample files in `aml/data/processed/sample/group/`) when `review_alert` is
called without an explicit `related_transactions` argument. The loader includes
the selected transaction and up to 20 most recent transactions from the prior 48
hours that involve either alert account. It returns explicit source columns only,
excludes training labels, assigns stable transaction IDs, and adds a coverage
note that states the subsample limitation (history is complete for seed accounts
only) and whether the history was capped. When the local source files are
missing, the review records that history could not be retrieved instead of
presenting the empty result as proof that no transactions occurred. Callers can
still pass `related_transactions` to provide their own source rows.

Regulatory passages are retrieved locally by `agents/regulation_retriever.py`.
The retriever uses BM25-style term ranking and a small, documented AML topic
map (customer due diligence, monitoring, reporting, risk assessment, records,
transfers and criminal law). Words are compared without their endings, so "reports" finds
"reporting". This improves wording matches but does not interpret legislation. When a case date is supplied, sources whose available
version is dated after the case, or whose regulation generally applies only
after the case, are excluded from the returned passages. So is the 2024 text of Directive
(EU) 2015/849 where the 2021 text applies, and the other way round. The coverage note lists
those exclusions. Directives and guidelines that predate the case still require
checking national implementation or supervisory adoption; the date filter does
not make a final legal-applicability decision.

A passage is one whole provision: a numbered paragraph with all its points, or an article
that has no numbered paragraphs. It is cited exactly ("Article 18, paragraph 2, points (i)
to (iv)"). Long provisions are divided between points or sentences, never inside one; each
part repeats the introduction of the list, marks what is left out with "[...]", and says
which part it is. The article's title helps the search but is not part of the quoted text.
Preambles, footnotes, headings, signatures and correlation tables are not searched, because
none of them is a rule that can be cited.

An evidence ID depends on the citation and the text. Reviews saved before this rule keep
the passages they were saved with, and their regulation IDs do not match a new search.

Alerts are reviewed with one fixed query (`ALERT_LAW_QUERY` in `agents/service.py`):
examining unusual transactions, reporting to the FIU, and the money laundering offence.
Currencies, countries and amounts are not searched for, because the law does not mention
them and they only brought up unrelated articles. So alerts with the same date receive the
same passages; the law does not tell one alert from another. An alert gets at most five
passages and two per act, because they go into every review. A search by an agent returns ten
from any act: most rules for a 2022 alert are in one directive.

The agents are told to write a search in the words of the law, because analysts and laws use
different words (`LEGAL_QUERY_ADVICE` in `agents/prompts.py`); the chat agent is also told to
search two or three times. A question then costs about 2,000 to 4,500 tokens of legal text.

The service records searchable and
missing sources, as well as the topics used for retrieval. A lack of a matching
passage is reported explicitly. Results
remain bounded and attributable: title, article/paragraph, version, application
note, case-date status and official URL travel with each excerpt. For local
offline use, the corpus is already saved under `agents/legislations/`. To
refresh the registered EUR-Lex HTML sources explicitly, run
`python -m agents.regulation_retriever --download`; this command is not run
automatically during case review.

Run the local retrieval seed benchmark without an API:

```bash
python -B -m agents.evaluate_regulation_retrieval
```

It reports Hit@5 and MRR@5 for six query/article targets and prints the ranked
temporally eligible passages and the case-date exclusions. This small seed set is a regression check,
not an independently validated legal benchmark; a qualified reviewer must
confirm the expected references before its scores are used as evidence of
retrieval quality.

The same command also runs 102 questions (`agents/retrieval_questions.json`): 34 topics, each
asked in a short, a legal and a plain way. A question counts when a passage returned holds the
text of the answer. Each is searched as typed, and with the searches a chat assistant wrote
after reading the tool's description:

| | as typed | assistant |
|---|---|---|
| first set | 30/72 | 69/72 |
| second set | 15/30 | 29/30 |

Read these numbers with care:

- AI reviewers wrote the questions and answers without seeing search results. No lawyer has
  checked them.
- The assistant was Claude Haiku in a simulation: it wrote its searches from this app's own
  instructions, but not inside the running app. Another model may do worse.
- They measure whether the answer is among the passages, not whether the agent then uses it well.
- The first set was used to choose the number of passages. The second was written afterwards and
  run once. Now that both are known, tuning on them would make the scores mean less.

### Semantic search (optional)

Keyword search misses a rule that uses other words than the question. With
`REGULATION_SEARCH=hybrid`, `search_regulations` also compares the question with every passage
by meaning, using a small model that runs on this computer (`agents/semantic_search.py`). Set it
up once per computer; this downloads 24 MB from Hugging Face:

```bash
uv sync --extra semantic
uv run --extra semantic python -m agents.semantic_search
```

Then add `REGULATION_SEARCH=hybrid` to `.env`. A later `uv sync` without `--extra semantic`
removes the packages again.

- The two rankings are joined by place (reciprocal rank fusion), because their scores are on
  different scales. `matched_by` shows both places: `keyword 2, semantic 5`.
- The date filter, the number of passages and the citations are the same as in keyword search.
  The text is the law's own; the model only ranks it.
- If the model is missing, damaged or fails, keyword search is used and `coverage_note` says so.
- The downloaded files must have the SHA-256 written in the code, or they are refused.
- The law attached to an alert always comes from keyword search with its fixed query, so an
  alert gets the same law on every computer.
- An unrelated question can still return passages. A passage found is not one that applies.
- `onnxruntime` has no build for Intel Macs, and Streamlit Community Cloud installs neither the
  extra packages nor the model. Both use keyword search.

What it adds, on the same 102 questions (measured 29 Dec 2026, the same result on three runs):

| | as typed | assistant |
|---|---|---|
| keyword | 45/102 | 98/102 |
| hybrid | 73/102 | 101/102 |

So it helps most when a question is searched as typed. When the agent writes the searches, as it
does in the app, keyword search already finds almost everything and the model adds little.

Measure it again with:

```bash
uv run --extra semantic python -m agents.evaluate_regulation_retrieval --mode hybrid
```

### Sources

The corpus also includes the actual AMLR (Regulation (EU) 2024/1624), retrieved
as official English XHTML from the EU Publications Office CELLAR endpoint and
cited through EUR-Lex. Its general application date is 10 July 2027. For cases
dated before that application date, the retriever excludes it and lists the
exclusion in the coverage note. With no case date supplied, temporal filtering
cannot be applied and the full local corpus remains searchable.
The old file named `duplicate_regulation_eu_2023_1113_misnamed_2024_1624.pdf`
remains Regulation (EU) 2023/1113; it is not used as the AMLR source. The
retriever also includes a 2021 consolidated Directive (EU) 2015/849 for the
2022 example date, alongside the 2024 consolidation for current reference.

`agents/reference_cases/show_simulated_debate.py` attaches retrieved passages
from Directive (EU) 2015/849 Articles 1 and 33 before calling
`run_mediated_debate()`. It supplies the case date to retrieval, so later or not-yet-
generally-applicable sources are excluded. It also notes the jurisdictional
limit: no national statute or regulated-entity status is supplied. The prosecution,
defense, debate and mediation text is prewritten for demonstration; only the retrieval,
evidence-ID checks and orchestration are executed. Run it from the repository
root in the `clear-aml` environment with `python -m agents.reference_cases.show_simulated_debate`.
No model API calls are made.

To run an automated end-to-end test of the simulated prosecution, defense,
debate and mediator conversation:

```bash
python -B -m unittest agents.tests.test_reference_case_debate -v
```

The test injects prewritten responses, so it runs the full orchestration without
calling a model API.

### Offline debate checks

Run `python -B -m unittest agents.tests.test_debate -v` to check all nine
position pairs, selective replies, invalid targets, citations and partial
failures. The simulated demo checks orchestration, not model reasoning.

### IBM alert integration

The review service uses the local preprocessing and modelling outputs described
above. On a new checkout, check that the six feature and metadata files, joined
history and saved model come from compatible runs. The CLI can list alerts
from `aml/models/test_scores.parquet` alone, but reviewing one also requires
the features and model. Check the history coverage note before interpreting
an empty history.

Use the scikit-learn version used to train the saved model. An earlier check
loaded a 1.5.2 estimator with 1.9.1. A successful load does not guarantee
identical predictions. When changing versions, compare a day's scores with
the modelling notebook.

Offline tests use small parquet files and simulated reports. They check daily
scoring, row alignment, duplicate IDs, eligibility and exclusion of training
labels from prompts. They do not measure real report quality.

For manual review without the Mediator, see
[Run a debate](evaluation/evaluation_criteria.md#run-a-debate).
IBM validation alerts 3654766 and 3724563 were reviewed in Langfuse before
the latest debate prompt changes. Those runs do not evaluate the revised prompts.

## Historical evaluation records (fixed evidence workflow)

These results describe the earlier fixed-evidence workflow. They do not
measure the performance of the agents that now select their own tools.

Prompt-only revisions were insufficient. A bounded editing pass, Anthropic JSON
schema and larger response cap addressed separate writing/format problems, but
the Haiku runs still contained substantive errors. Sonnet improved coverage but
had remaining omissions. With identical final prompts, two consecutive Opus sets
(six reports each) met the development criteria in qualitative assistant review.
All 22 offline tests passed. The final reports contain 10 and 11 findings across
six reports, versus 33 in the original baseline; counts alone are not quality.
Runtime code for both sets is commit `dd0fbbd`.

The paid runner defaults to cases 01–03. Select case 04 explicitly with
`--cases 04_documented_payment`. Case 05 is an offline rejection test.
A repeat on the original cases is a consistency check, not an independent evaluation set.
The [evaluation plan](evaluation/evaluation_criteria.md) combines these checks
with IBM alerts and human assessment. The Project Guidelines recommend 10–20
inputs. Expected answers stay outside the model prompts.

## Module responsibilities

- `config.py`: provider, model, credentials and response budget.
- `contracts.py`: shared data shapes, JSON schema and structural validation.
- `case_context.py`: evidence construction and stable IDs.
- `prompts.py`: role, draft and editing instructions.
- `llm.py`: provider calls, parsing and validation of both stages.
- `prosecution.py` / `defense.py`: role entry points requiring a true alert.
- `mediator.py`: evidence-based synthesis after the optional debate.
- `orchestrator.py`: independent reviews on the same context.
- `service.py`: prepared-data scoring and handoff to the agents.

## Running a new experiment

`agents/reference_cases/run_agent_iteration.py` runs the selected fictional cases and saves
one TXT per case, with both role reports in each file. It does not train a model,
change prompts, grade prose automatically, or generate new cases. Errors are
recorded as NOT GRADED. Allow up to 16 model calls per case, or 48 for the default three cases.

Read instructions without calling the API:

```powershell
.\.venv\Scripts\python.exe -B agents/reference_cases/run_agent_iteration.py --help
```

Only when intentionally starting a new paid experiment:

```powershell
.\.venv\Scripts\python.exe -B agents/reference_cases/run_agent_iteration.py new_experiment_name
```

Choose a new name each time. Existing outputs are never overwritten. Use
`--output-dir` to choose a different folder. Assess the results afterwards against
the fixture evaluation criteria; creating a file does not mean the report passed.
