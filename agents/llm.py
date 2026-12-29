"""Generate and parse structured reports, debate turns and mediator assessments."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace

from agents import config, tracing
from agents.case_context import compact_records
from agents.contracts import (
    REPORT_JSON_SCHEMA,
    REPLY_JSON_SCHEMA,
    REBUTTAL_JSON_SCHEMA,
    ProsecutionRebuttal,
    AgentName,
    AgentReport,
    Evidence,
    Finding,
    DefenseReply,
    ReplyFinding,
    MediatorFinding,
    MediatorResolution,
    debate_record,
    mediation_json_schema,
    pending_findings,
    unrebutted_objections,
    validate_reply,
    validate_report,
    validate_mediation,
)
from agents.prompts import (
    MEDIATOR_SYSTEM_PROMPT,
    REVISION_SYSTEM_PROMPTS,
    SYSTEM_PROMPTS,
    DEFENSE_REPLY_SYSTEM_PROMPT,
    build_mediator_prompt,
    build_followup_prompt,
    REBUTTAL_SYSTEM_PROMPT,
    FINAL_DEFENSE_SYSTEM_PROMPT,
    build_defense_reply_prompt,
    build_revision_prompt,
    build_user_prompt,
)

# Tests can supply a fake function with the same two text inputs as the API.
# This lets us test the flow without sending requests or spending API credit.
TextGenerator = Callable[[str, str], str]


class _Citations:
    """Keep long evidence IDs out of model responses without dropping facts."""

    def __init__(self, evidence: Sequence[Evidence], *, compact: bool):
        # E1 means the first fact in THIS packet only. The two agents may
        # see different evidence, so never share their short labels.
        self.encode = {
            item.id: f"E{i}" if compact else item.id
            for i, item in enumerate(evidence, start=1)
        }
        self.decode = {label: original for original, label in self.encode.items()}
        if compact:
            self.json = json.dumps(
                compact_records(evidence, self.encode), ensure_ascii=False, separators=(",", ":")
            )
        else:
            # Keep the original format for scripts that supply their own answers.
            self.json = json.dumps([asdict(item) for item in evidence], ensure_ascii=False)

    def for_prompt(self, report: AgentReport | DefenseReply | ProsecutionRebuttal):
        # The reply and mediator use a new, shared packet. Relabel the
        # previous arguments to match it, without changing the saved reports.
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
    """Send prompts to the configured provider and return its text response."""
    user_prompt = (
        "Each key in facts (e.g. E1) is an evidence ID. Cite those keys in evidence_ids.\n"
        + user_prompt
    )
    # Independent reports keep their existing schema. The debate reply supplies
    # its own schema because it must identify the arguments being answered.
    schema = REPORT_JSON_SCHEMA if json_schema is None else json_schema
    if not config.API_KEY:
        raise RuntimeError(f"{config.KEY_NAME} is empty. Add it to the project .env file.")
    # One generation per provider call: model, prompts, response, tokens and errors.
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
    """Make the provider request and record its response on the generation."""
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

        client = anthropic.Anthropic(api_key=config.API_KEY)
        # Send the instructions, case text and required answer format together.
        # The schema controls the format, not whether the claims are correct.
        response = client.messages.create(
            model=config.MODEL,
            max_tokens=config.ANTHROPIC_MAX_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        generation.update(
            output=text,
            usage_details=tracing.anthropic_usage(response),
            metadata={"stop_reason": response.stop_reason},
        )
        # A token-limited response is incomplete even if its text happens to
        # parse as JSON. Reject it before parsing rather than repairing or
        # silently accepting a partial report. Retrying is a separate decision.
        if response.stop_reason == "max_tokens":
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
    """Convert provider JSON to the shared report type, rejecting bad shapes."""
    # The API returns text. Turn it into Python data before checking its fields.
    # Reject a response for the wrong role: defense must not become prosecution.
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
    """Draft, revise once against the same evidence, and validate both reports."""
    if agent not in SYSTEM_PROMPTS:
        raise ValueError(f"Unsupported agent: {agent!r}.")

    # Step 1: turn the supplied facts into text that the model can read.
    # Both the first draft and its revision receive this same evidence text.
    # Scripted tests use their original fixture IDs. Live calls use short labels.
    citations = _Citations(evidence, compact=text_generator is None)
    user_prompt = build_user_prompt(agent, citations.json)
    # Step 2: use the fake function in tests, or the real API in a live review.
    generate = text_generator or _generate_text
    # Each step is traced, so a failed check is visible on the step that failed.
    with tracing.observation(f"{agent} draft"):
        response_text = generate(SYSTEM_PROMPTS[agent], user_prompt)
        # Step 3: check the draft before asking the model to edit it.
        # A broken draft stops here; it is not silently accepted.
        report = _parse_report(response_text, agent)
        validate_report(replace(report, findings=citations.restore(report.findings)), evidence)

    # Step 4: ask the same model to edit its own draft ONCE.
    # It checks wording and references using the original facts.
    # It never sees the other agent's report. This is not a debate.
    # Editing can still make mistakes, so the revised report needs checking too.
    revision_prompt = build_revision_prompt(
        agent, json.dumps(asdict(report), ensure_ascii=False), citations.json
    )
    with tracing.observation(f"{agent} revision"):
        revised_text = generate(REVISION_SYSTEM_PROMPTS[agent], revision_prompt)
        # Step 5: check and return the revised version, not the original draft.
        # If this check fails, report the error instead of hiding it.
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
    """Generate the opening Defense reply in one call. Later turns use generate_followup."""
    # Stop before spending a call if either initial report is invalid.
    if prosecution.agent != "prosecution" or defense.agent != "defense":
        raise ValueError("debate requires prosecution and defense reports in that order.")
    validate_report(prosecution, evidence)
    validate_report(defense, evidence)
    citations = _Citations(evidence, compact=text_generator is None)
    prompt = build_defense_reply_prompt(
        citations.for_prompt(prosecution), citations.for_prompt(defense), citations.json
    )
    reply = _generate_turn("defense", DEFENSE_REPLY_SYSTEM_PROMPT, prompt, citations, text_generator)
    validate_reply(reply, prosecution, evidence)
    return reply


def generate_followup(evidence, prosecution, first, *, rebuttal=None, pending=None, text_generator=None):
    """Only the final defense turn receives a rebuttal and a list of pending points."""
    citations = _Citations(evidence, compact=text_generator is None)
    prompt = build_followup_prompt(
        citations.for_prompt(prosecution), citations.for_prompt(first), citations.json,
        rebuttal=citations.for_prompt(rebuttal) if rebuttal else None, pending=pending,
    )
    if rebuttal is None:
        return _generate_turn("prosecution", REBUTTAL_SYSTEM_PROMPT, prompt, citations, text_generator)
    return _generate_turn("defense", FINAL_DEFENSE_SYSTEM_PROMPT, prompt, citations, text_generator)


def _generate_turn(speaker, system, prompt, citations, text_generator):
    """One generation per turn. Restore case IDs before returning to the orchestrator."""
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
    """Turn {"finding_2": {...}} into [{"prosecution_finding": 2, ...}]."""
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
) -> MediatorResolution:
    """Assess every prosecution finding against both positions and original evidence.

    rejected is the validation error of the previous answer, when this is a retry.
    """
    # Validate all inputs before sending arguments to another model call.
    validate_report(prosecution, evidence)
    validate_report(defense, evidence)
    validate_reply(reply, prosecution, evidence)
    # Points still open after the rebuttal that the final defense turn skipped.
    unanswered = set()
    if rebuttal is not None and response is not None:
        answered = {item.prosecution_finding for item in response.replies}
        unanswered = pending_findings(reply, rebuttal, evidence) - answered
    # Defense objections the rebuttal skipped (validation run 3254461 v4).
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
    )
    if text_generator is not None:
        answer = text_generator(MEDIATOR_SYSTEM_PROMPT, prompt)
    else:
        # One required key per finding, so no finding can be left out.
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
    # The model answers with named keys (finding_1, ...); scripted answers may
    # still use the numbered list. Both become the same list here.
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
        # The debate sentence comes from the recorded positions, not from the model.
        findings.append(MediatorFinding(
            **item,
            debate=debate_record(item.get("prosecution_finding"), reply, rebuttal, response),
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
