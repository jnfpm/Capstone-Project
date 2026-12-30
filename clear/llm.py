"""Ask the AI for the reports, debate turns and mediator's answer, and check what comes back."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace

from clear import config, tracing
from clear.case_context import compact_records
from clear.contracts import (
    REBUTTAL_JSON_SCHEMA,
    REPLY_JSON_SCHEMA,
    REPORT_JSON_SCHEMA,
    AgentName,
    AgentReport,
    DefenseReply,
    Evidence,
    Finding,
    MediatorFinding,
    MediatorResolution,
    ProsecutionRebuttal,
    ReplyFinding,
    debate_record,
    mediation_json_schema,
    pending_findings,
    unrebutted_objections,
    validate_mediation,
    validate_reply,
    validate_report,
)
from clear.prompts import (
    DEFENSE_REPLY_SYSTEM_PROMPT,
    FINAL_DEFENSE_SYSTEM_PROMPT,
    MEDIATOR_SYSTEM_PROMPT,
    REBUTTAL_SYSTEM_PROMPT,
    REVISION_SYSTEM_PROMPTS,
    SYSTEM_PROMPTS,
    build_defense_reply_prompt,
    build_followup_prompt,
    build_mediator_prompt,
    build_revision_prompt,
    build_user_prompt,
)

# In tests we pass in a fake function instead of the real AI, so we can try the whole
# review without spending API credit.
TextGenerator = Callable[[str, str], str]


def evidence_labels(evidence: Sequence[Evidence], *, compact: bool) -> dict[str, str]:
    """The label the AI sees for each evidence ID: E1, E2... or, in tests, the ID itself.

    The mediator's checks use these too, so they name facts the way its prompt does.
    """
    # E1 is just the first fact in this list. Prosecution and defense may have seen
    # different evidence, so E1 can mean something else for each of them.
    return {
        item.id: f"E{i}" if compact else item.id
        for i, item in enumerate(evidence, start=1)
    }


class _Citations:
    """Swap the long evidence IDs for short labels like E1, and swap them back afterwards."""

    def __init__(self, evidence: Sequence[Evidence], *, compact: bool):
        self.encode = evidence_labels(evidence, compact=compact)
        self.decode = {label: original for original, label in self.encode.items()}
        if compact:
            self.json = json.dumps(
                compact_records(evidence, self.encode), ensure_ascii=False, separators=(",", ":")
            )
        else:
            # Tests write their own answers with the full IDs, so there we keep them.
            self.json = json.dumps([asdict(item) for item in evidence], ensure_ascii=False)

    def for_prompt(self, report: AgentReport | DefenseReply | ProsecutionRebuttal):
        # In the debate everyone sees the same evidence list, so we relabel the earlier
        # arguments to match it. The saved reports don't change.
        if isinstance(report, (DefenseReply, ProsecutionRebuttal)):
            return replace(report, replies=self._translate(report.replies, self.encode))
        return replace(report, findings=self._translate(report.findings, self.encode))

    def restore(self, items):
        return self._translate(items, self.decode)

    @staticmethod
    def _translate(items, mapping):
        try:
            return [
                replace(item, evidence_ids=[mapping[key] for key in item.evidence_ids])
                for item in items
            ]
        except KeyError as error:
            raise ValueError(f"unknown evidence IDs: {error.args[0]!r}") from error


def _generate_text(
    system_prompt: str, user_prompt: str, *, json_schema: dict | None = None
) -> str:
    """Send the prompts to the AI and return the text it answers with."""
    user_prompt = (
        "Each key in facts (e.g. E1) is an evidence ID. Cite those keys in evidence_ids.\n"
        + user_prompt
    )
    # Reports use the normal form. Debate turns and the mediator bring their own.
    schema = REPORT_JSON_SCHEMA if json_schema is None else json_schema
    if not config.API_KEY:
        raise RuntimeError(f"{config.KEY_NAME} is empty. Add it to the project .env file.")
    # Each call is recorded in the trace, with its prompts, answer, tokens and any error.
    with tracing.observation(
        "model-call",
        as_type="generation",
        model=config.MODEL,
        input={"system": system_prompt, "user": user_prompt},
    ) as generation:
        return _call_provider(system_prompt, user_prompt, schema, generation)


def _call_provider(
    system_prompt: str, user_prompt: str, schema: dict, generation: tracing.Observation
) -> str:
    """Make the actual request to Google or Anthropic and record the answer in the trace."""
    if config.PROVIDER == "google":
        from google import genai

        client = genai.Client(api_key=config.API_KEY)
        response = client.models.generate_content(
            model=config.MODEL,
            contents=user_prompt,
            config={
                "system_instruction": system_prompt,
                "response_mime_type": "application/json",
            },
        )
        generation.update(output=response.text, usage_details=tracing.google_usage(response))
        if not response.text:
            raise RuntimeError("Google returned an empty response.")
        return response.text

    if config.PROVIDER == "anthropic":
        import anthropic

        anthropic_client = anthropic.Anthropic(api_key=config.API_KEY)
        # The schema makes sure the form is filled in properly, not that the claims are right.
        message = anthropic_client.messages.create(
            model=config.MODEL,
            max_tokens=config.ANTHROPIC_MAX_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = "".join(
            block.text for block in message.content if block.type == "text"
        )
        generation.update(
            output=text,
            usage_details=tracing.anthropic_usage(message),
            metadata={"stop_reason": message.stop_reason},
        )
        # If the model ran out of space, its answer was cut short. We reject it, even if
        # what's there looks complete.
        if message.stop_reason == "max_tokens":
            raise RuntimeError(
                "Anthropic stopped at the response token limit "
                f"(ANTHROPIC_MAX_TOKENS={config.ANTHROPIC_MAX_TOKENS}). "
                "The report is incomplete and was not accepted. "
                "Increase the budget or reduce the requested output before retrying."
            )
        if not text:
            raise RuntimeError("Anthropic returned an empty response.")
        return text

    raise ValueError(f"Unsupported provider: {config.PROVIDER!r}.")


def _parse_report(response_text: str, expected_agent: AgentName) -> AgentReport:
    """Turn the AI's text into a report, and reject it if something is missing or extra."""
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError as error:
        raise ValueError("The language model response was not valid JSON.") from error

    if not isinstance(payload, dict) or set(payload) != {"agent", "findings"}:
        raise ValueError("The language model response must contain agent and findings.")
    if payload["agent"] != expected_agent:
        raise ValueError(f"The language model response agent must be {expected_agent!r}.")
    if not isinstance(payload["findings"], list):
        raise ValueError("The language model findings must be a list.")

    findings = []
    for number, item in enumerate(payload["findings"], start=1):
        if not isinstance(item, dict) or set(item) != {"claim", "evidence_ids"}:
            raise ValueError(f"Finding {number} must contain claim and evidence_ids.")
        if not isinstance(item["claim"], str):
            raise ValueError(f"Finding {number} claim must be text.")
        evidence_ids = item["evidence_ids"]
        if not isinstance(evidence_ids, list) or not all(
            isinstance(evidence_id, str) for evidence_id in evidence_ids
        ):
            raise ValueError(f"Finding {number} evidence_ids must be a list of strings.")
        findings.append(Finding(claim=item["claim"], evidence_ids=evidence_ids))

    return AgentReport(agent=expected_agent, findings=findings)


def generate_report(
    agent: AgentName,
    evidence: Sequence[Evidence],
    *,
    text_generator: TextGenerator | None = None,
) -> AgentReport:
    """Write one side's report in two calls: a first draft, then an edited version."""
    if agent not in SYSTEM_PROMPTS:
        raise ValueError(f"Unsupported agent: {agent!r}.")

    # The draft and the edit both work from this same evidence.
    citations = _Citations(evidence, compact=text_generator is None)
    user_prompt = build_user_prompt(agent, citations.json)
    generate = text_generator or _generate_text
    # We trace the two steps separately, so it's easy to see which one failed.
    with tracing.observation(f"{agent} draft"):
        response_text = generate(SYSTEM_PROMPTS[agent], user_prompt)
        # If the draft is broken, we stop here instead of paying for an edit.
        report = _parse_report(response_text, agent)
        validate_report(replace(report, findings=citations.restore(report.findings)), evidence)

    # Now the model edits its own draft, comparing it with the evidence. It still hasn't seen
    # the other side's report: the debate comes later.
    revision_prompt = build_revision_prompt(
        agent, json.dumps(asdict(report), ensure_ascii=False), citations.json
    )
    with tracing.observation(f"{agent} revision"):
        revised_text = generate(REVISION_SYSTEM_PROMPTS[agent], revision_prompt)
        # The edit can add new mistakes, so we check it again. If it fails, we don't go back
        # to the draft: the error is reported.
        revised_report = _parse_report(revised_text, agent)
        revised_report = replace(revised_report, findings=citations.restore(revised_report.findings))
        validate_report(revised_report, evidence)
    return revised_report


def generate_defense_reply(
    evidence: Sequence[Evidence],
    prosecution: AgentReport,
    defense: AgentReport,
    *,
    text_generator: TextGenerator | None = None,
) -> DefenseReply:
    """Ask the defense for its first reply. generate_followup handles the later turns."""
    # We check both reports first, so we don't pay for a call that can't work.
    if prosecution.agent != "prosecution" or defense.agent != "defense":
        raise ValueError("debate requires prosecution and defense reports in that order.")
    validate_report(prosecution, evidence)
    validate_report(defense, evidence)
    citations = _Citations(evidence, compact=text_generator is None)
    prompt = build_defense_reply_prompt(
        citations.for_prompt(prosecution), citations.for_prompt(defense), citations.json
    )
    reply: DefenseReply = _generate_turn(
        "defense", DEFENSE_REPLY_SYSTEM_PROMPT, prompt, citations, text_generator
    )
    validate_reply(reply, prosecution, evidence)
    return reply


def generate_followup(evidence, prosecution, first, *, rebuttal=None, pending=None, text_generator=None):
    """Ask for the prosecution's rebuttal or, if we already have one, the defense's last reply."""
    citations = _Citations(evidence, compact=text_generator is None)
    prompt = build_followup_prompt(
        citations.for_prompt(prosecution), citations.for_prompt(first), citations.json,
        rebuttal=citations.for_prompt(rebuttal) if rebuttal else None, pending=pending,
    )
    if rebuttal is None:
        return _generate_turn("prosecution", REBUTTAL_SYSTEM_PROMPT, prompt, citations, text_generator)
    return _generate_turn("defense", FINAL_DEFENSE_SYSTEM_PROMPT, prompt, citations, text_generator)


def _generate_turn(speaker, system, prompt, citations, text_generator):
    """Make one debate turn: ask the AI, check the form and put the real evidence IDs back."""
    schema = REBUTTAL_JSON_SCHEMA if speaker == "prosecution" else REPLY_JSON_SCHEMA
    if text_generator is not None:
        response = text_generator(system, prompt)
    else:
        response = _generate_text(system, prompt, json_schema=schema)
    try:
        payload = json.loads(response)
    except json.JSONDecodeError as error:
        raise ValueError("The debate reply was not valid JSON.") from error
    if not isinstance(payload, dict) or set(payload) != {"agent", "replies"}:
        raise ValueError("The debate reply must contain agent and replies.")
    if payload["agent"] != speaker or not isinstance(payload["replies"], list):
        raise ValueError(f"The reply requires agent='{speaker}' and a replies list.")
    replies = []
    for item in payload["replies"]:
        if not isinstance(item, dict) or set(item) != {
            "prosecution_finding", "position", "claim", "evidence_ids"
        }:
            raise ValueError("Each reply needs prosecution_finding, position, claim and evidence_ids.")
        if not isinstance(item["claim"], str):
            raise ValueError("A reply claim must be text.")
        if not isinstance(item["evidence_ids"], list) or not all(
            isinstance(value, str) for value in item["evidence_ids"]
        ):
            raise ValueError("Reply evidence_ids must be a list of strings.")
        replies.append(ReplyFinding(**item))
    turn = ProsecutionRebuttal if speaker == "prosecution" else DefenseReply
    return turn(agent=speaker, replies=citations.restore(replies))


def _numbered_findings(named: dict) -> list:
    """Turn the mediator's named fields into a list: "finding_2" becomes finding number 2."""
    findings = []
    for key, item in named.items():
        number = key.removeprefix("finding_")
        if key == number or not number.isdigit() or not isinstance(item, dict):
            raise ValueError(f"Mediator finding key {key!r} is invalid.")
        if "prosecution_finding" in item:
            raise ValueError(f"Mediator finding {key} must not repeat its number.")
        findings.append({"prosecution_finding": int(number), **item})
    return findings


def generate_mediator_resolution(
    evidence: Sequence[Evidence],
    prosecution: AgentReport,
    defense: AgentReport,
    reply: DefenseReply,
    *,
    rebuttal: ProsecutionRebuttal | None = None,
    response: DefenseReply | None = None,
    stop_reason: str | None = None,
    text_generator: TextGenerator | None = None,
    rejected: str | None = None,
    checks: dict | None = None,
) -> MediatorResolution:
    """Ask the mediator to assess every prosecution finding, and check its answer.

    On a second attempt, rejected says what was wrong with the first answer. checks are the
    mediator's own lookups from before (clear/tools/mediator_tools.py), if it made any.
    """
    # Everything the mediator will read is checked before we pay for the call.
    validate_report(prosecution, evidence)
    validate_report(defense, evidence)
    validate_reply(reply, prosecution, evidence)
    # We tell the mediator what was left without an answer: first, the open points that the
    # defense skipped in its last turn.
    unanswered = set()
    if rebuttal is not None and response is not None:
        answered = {item.prosecution_finding for item in response.replies}
        unanswered = pending_findings(reply, rebuttal, evidence) - answered
    # Then, the defense's objections that the prosecution skipped.
    unrebutted = unrebutted_objections(reply, rebuttal) if rebuttal is not None else set()
    citations = _Citations(evidence, compact=text_generator is None)
    prompt = build_mediator_prompt(
        citations.for_prompt(prosecution), citations.for_prompt(defense),
        citations.for_prompt(reply), citations.json,
        citations.for_prompt(rebuttal) if rebuttal else None,
        citations.for_prompt(response) if response else None,
        stop_reason,
        unanswered=unanswered,
        unrebutted=unrebutted,
        rejected=rejected,
        checks=checks,
    )
    if text_generator is not None:
        answer = text_generator(MEDIATOR_SYSTEM_PROMPT, prompt)
    else:
        # Each finding has its own required field, so the model can't leave one out.
        answer = _generate_text(
            MEDIATOR_SYSTEM_PROMPT, prompt,
            json_schema=mediation_json_schema(len(prosecution.findings)),
        )

    try:
        payload = json.loads(answer)
    except json.JSONDecodeError as error:
        raise ValueError("The mediator response was not valid JSON.") from error
    if not isinstance(payload, dict) or set(payload) != {
        "agent", "findings", "open_questions", "summary"
    }:
        raise ValueError(
            "The mediator response must contain agent, findings, open_questions and summary."
        )
    # The real AI answers with named fields (finding_1, ...), but some tests still use a
    # list. Here we turn both into the same list.
    if isinstance(payload["findings"], dict):
        payload["findings"] = _numbered_findings(payload["findings"])
    if payload["agent"] != "mediator" or not isinstance(payload["findings"], list):
        raise ValueError("The mediator response requires agent='mediator' and a findings list.")

    findings = []
    for number, item in enumerate(payload["findings"], start=1):
        expected_fields = {
            "prosecution_finding",
            "outcome",
            "assessment",
            "evidence_ids",
            "open_questions",
        }
        if not isinstance(item, dict) or set(item) != expected_fields:
            raise ValueError(f"Mediator finding {number} has an invalid shape.")
        if not isinstance(item["assessment"], str):
            raise ValueError(f"Mediator finding {number} assessment must be text.")
        if not isinstance(item["evidence_ids"], list) or not all(
            isinstance(value, str) for value in item["evidence_ids"]
        ):
            raise ValueError(f"Mediator finding {number} evidence_ids must be strings.")
        if not isinstance(item["open_questions"], list):
            raise ValueError(f"Mediator finding {number} open_questions must be a list.")
        # Our code writes the sentence about the debate, because the model got it wrong before.
        findings.append(MediatorFinding(
            **item,
            debate=debate_record(item["prosecution_finding"], reply, rebuttal, response),
        ))

    if not isinstance(payload["summary"], str):
        raise ValueError("The mediator summary must be text.")
    if not isinstance(payload["open_questions"], list) or not all(
        isinstance(value, str) for value in payload["open_questions"]
    ):
        raise ValueError("The mediator open_questions must be a list of strings.")
    resolution = MediatorResolution(
        agent="mediator",
        findings=citations.restore(findings),
        open_questions=payload["open_questions"],
        summary=payload["summary"],
    )
    validate_mediation(resolution, prosecution, defense, reply, evidence)
    return resolution
