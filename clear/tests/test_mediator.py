"""Mediator contract and prompt tests that do not call a real model."""

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import ANY, patch

# Add the repository root when this file is run directly.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from clear.case_context import CaseContext
from clear.contracts import (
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
    validate_mediation,
)
from clear.llm import generate_mediator_resolution
from clear.orchestrator import (
    DebateResult,
    run_mediated_debate,
)
from clear.prompts import build_mediator_prompt


class MediatorTests(unittest.TestCase):
    """Keep mediation bounded to numbered findings and original evidence."""

    def setUp(self):
        self.evidence = [
            Evidence(
                id="tx-1",
                source="transaction",
                reference="transaction 1",
                description="The transfer was cross-border.",
            )
        ]
        self.prosecution = AgentReport(
            "prosecution",
            [Finding("The transfer crossed a border.", ["tx-1"])],
        )
        self.defense = AgentReport(
            "defense",
            [Finding("The transfer alone does not establish wrongdoing.", ["tx-1"])],
        )
        self.reply = DefenseReply(
            "defense",
            [
                ReplyFinding(
                    prosecution_finding=1,
                    position="qualify",
                    claim="The transfer alone does not establish wrongdoing.",
                    evidence_ids=["tx-1"],
                )
            ],
        )
        self.resolution = MediatorResolution(
            "mediator",
            [
                MediatorFinding(
                    prosecution_finding=1,
                    outcome="inconclusive",
                    assessment="The transfer is cross-border, but the supplied fact "
                    "does not resolve the broader allegation.",
                    evidence_ids=["tx-1"],
                    open_questions=["What other transaction context is available?"],
                )
            ],
            open_questions=["Who owns the accounts?"],
            summary="The transfer is recorded. Its broader meaning is unresolved.",
        )

    def test_accepts_inconclusive_outcome_with_an_open_question(self):
        validate_mediation(
            self.resolution,
            self.prosecution,
            self.defense,
            self.reply,
            self.evidence,
        )

    def test_rejects_inconclusive_outcome_without_open_questions(self):
        finding = self.resolution.findings[0]
        resolution = replace(self.resolution, findings=[replace(finding, open_questions=[])])

        with self.assertRaisesRegex(ValueError, "must identify an open question"):
            validate_mediation(
                resolution,
                self.prosecution,
                self.defense,
                self.reply,
                self.evidence,
            )

    def test_requires_exactly_one_assessment_for_every_prosecution_finding(self):
        with self.assertRaisesRegex(ValueError, "assess every prosecution finding"):
            validate_mediation(
                MediatorResolution("mediator", []),
                self.prosecution,
                self.defense,
                self.reply,
                self.evidence,
            )

    def test_rejects_nonpositive_mediator_target(self):
        finding = self.resolution.findings[0]
        invalid = MediatorResolution(
            agent="mediator",
            findings=[replace(finding, prosecution_finding=0)],
        )

        with self.assertRaisesRegex(ValueError, "unknown prosecution finding"):
            validate_mediation(
                invalid, self.prosecution, self.defense, self.reply, self.evidence
            )

    def test_rejects_mediator_citations_outside_the_original_evidence(self):
        finding = self.resolution.findings[0]
        invalid = MediatorResolution(
            agent="mediator",
            findings=[replace(finding, evidence_ids=["invented"])],
        )

        with self.assertRaisesRegex(ValueError, "unknown evidence IDs"):
            validate_mediation(
                invalid, self.prosecution, self.defense, self.reply, self.evidence
            )

    def test_generates_resolution_from_arguments_separated_from_evidence(self):
        captured = {}

        def fake_generator(system_prompt, user_prompt):
            captured["system"] = system_prompt
            captured["user"] = user_prompt
            return json.dumps(
                {
                    "agent": "mediator",
                    "findings": [
                        {
                            "prosecution_finding": 1,
                            "outcome": "inconclusive",
                            "assessment": "The original fact supports the transfer "
                            "observation but not the broader allegation.",
                            "evidence_ids": ["tx-1"],
                            "open_questions": ["What was the payment's documented purpose?"],
                        }
                    ],
                    "open_questions": ["Who owns the accounts?"],
                    "summary": "The transfer is supported. The allegation is not resolved.",
                }
            )

        result = generate_mediator_resolution(
            self.evidence,
            self.prosecution,
            self.defense,
            self.reply,
            text_generator=fake_generator,
        )

        self.assertEqual(result.findings[0].outcome, "inconclusive")
        self.assertEqual(result.open_questions, ["Who owns the accounts?"])
        self.assertEqual(
            result.summary, "The transfer is supported. The allegation is not resolved."
        )
        self.assertIn("Do not decide guilt", captured["system"])
        self.assertIn("Prosecution arguments (not evidence)", captured["user"])
        self.assertIn("Original evidence:", captured["user"])

    def test_requires_a_case_summary(self):
        # Validation runs 3519372 v2 and 3254461 v6 gave no view of the whole case.
        for summary in ("", "   "):
            with self.subTest(summary=summary):
                with self.assertRaisesRegex(ValueError, "needs a case summary"):
                    validate_mediation(
                        replace(self.resolution, summary=summary),
                        self.prosecution, self.defense, self.reply, self.evidence,
                    )

    def test_rejects_blank_case_open_question(self):
        with self.assertRaisesRegex(ValueError, "invalid case open question"):
            validate_mediation(
                replace(self.resolution, open_questions=[" "]),
                self.prosecution, self.defense, self.reply, self.evidence,
            )

    def test_rejects_a_response_without_summary_or_case_questions(self):
        # The parser checks the whole shape before anything reaches the analyst.
        answer = {
            "agent": "mediator",
            "findings": [{
                "prosecution_finding": 1, "outcome": "supported",
                "assessment": "Recorded.", "evidence_ids": ["tx-1"], "open_questions": [],
            }],
            "open_questions": [],
            "summary": "The finding is supported. Nothing remains open.",
        }
        for missing in ("summary", "open_questions"):
            with self.subTest(missing=missing):
                partial = {key: value for key, value in answer.items() if key != missing}
                with self.assertRaisesRegex(ValueError, "must contain agent"):
                    generate_mediator_resolution(
                        self.evidence, self.prosecution, self.defense, self.reply,
                        text_generator=lambda system, user, body=partial: json.dumps(body),
                    )

    def test_prompt_separates_case_questions_and_recommendations(self):
        captured = {}

        def fake_generator(system_prompt, user_prompt):
            captured["system"] = system_prompt
            captured["user"] = user_prompt
            return json.dumps({
                "agent": "mediator",
                "findings": [{
                    "prosecution_finding": 1, "outcome": "supported",
                    "assessment": "Recorded.", "evidence_ids": ["tx-1"], "open_questions": [],
                }],
                "open_questions": [],
                "summary": "The finding is supported. Nothing remains open.",
            })

        generate_mediator_resolution(
            self.evidence, self.prosecution, self.defense, self.reply,
            text_generator=fake_generator,
        )
        self.assertIn("the decision to act belongs to the analyst", captured["system"])
        self.assertIn("once in the top-level open_questions", captured["system"])
        self.assertIn("The summary adds no new facts", captured["system"])
        example = json.loads(
            captured["user"].split("Response format:\n")[1].split("\n\n")[0]
        )
        self.assertEqual(list(example), ["agent", "findings", "open_questions", "summary"])

    def test_prompt_names_findings_the_defense_skipped(self):
        prosecution = AgentReport("prosecution", [
            *self.prosecution.findings,
            Finding("The transfer was sent at night.", ["tx-1"]),
            Finding("The transfer was large.", ["tx-1"]),
        ])
        captured = {}

        def fake_generator(system_prompt, user_prompt):
            captured["system"] = system_prompt
            captured["user"] = user_prompt
            return json.dumps({
                "agent": "mediator",
                "findings": [
                    {"prosecution_finding": n, "outcome": "inconclusive",
                     "assessment": "Defense did not address it.", "evidence_ids": ["tx-1"],
                     "open_questions": [f"Question {n}?"]}
                    for n in (1, 2, 3)
                ],
                "open_questions": [],
                "summary": "The findings stay open. Defense did not answer two of them.",
            })

        resolution = generate_mediator_resolution(
            self.evidence, prosecution, self.defense, self.reply,
            text_generator=fake_generator,
        )
        self.assertIn("its silence is not agreement", captured["system"])
        self.assertIn("Findings the defense reply did not address: 2, 3.", captured["user"])
        self.assertEqual(
            [finding.debate for finding in resolution.findings],
            [
                "Debate: Defense qualified it; Prosecution had no rebuttal turn.",
                "Debate: Defense did not address it; Prosecution had no rebuttal turn.",
                "Debate: Defense did not address it; Prosecution had no rebuttal turn.",
            ],
        )

        captured.clear()
        generate_mediator_resolution(
            self.evidence, self.prosecution, self.defense, self.reply,
            text_generator=lambda system, user: (
                captured.update(user=user) or self._answer_for_one()
            ),
        )
        self.assertNotIn("did not address", captured["user"])

    def test_prompt_names_findings_the_rebuttal_did_not_reply_to(self):
        # Validation run 3391195: the rebuttal answered finding 1 only, and the
        # mediator wrote "Prosecution maintained it" for findings 2 and 3.
        prosecution = AgentReport("prosecution", [
            *self.prosecution.findings,
            Finding("The transfer was sent at night.", ["tx-1"]),
            Finding("The transfer was large.", ["tx-1"]),
        ])
        reply = DefenseReply("defense", [
            ReplyFinding(1, "qualify", "Not alone.", ["tx-1"]),
            ReplyFinding(2, "agree", "Recorded.", ["tx-1"]),
            ReplyFinding(3, "qualify", "Size alone is not unusual.", ["tx-1"]),
        ])
        rebuttal = ProsecutionRebuttal("prosecution", [
            ReplyFinding(1, "revise", "Narrowed.", ["tx-1"]),
        ])
        captured = {}

        def fake_generator(system_prompt, user_prompt):
            captured["system"] = system_prompt
            captured["user"] = user_prompt
            return json.dumps({
                "agent": "mediator",
                "findings": [
                    {"prosecution_finding": n, "outcome": "supported",
                     "assessment": "Recorded.", "evidence_ids": ["tx-1"],
                     "open_questions": []}
                    for n in (1, 2, 3)
                ],
                "open_questions": [],
                "summary": "The finding is supported. Nothing remains open.",
            })

        resolution = generate_mediator_resolution(
            self.evidence, prosecution, self.defense, reply,
            rebuttal=rebuttal, text_generator=fake_generator,
        )
        # The debate sentence is written by the code, so it cannot say "maintained".
        self.assertEqual(
            [finding.debate for finding in resolution.findings],
            [
                "Debate: Defense qualified it; Prosecution revised it.",
                "Debate: Defense agreed; Prosecution did not reply.",
                "Debate: Defense qualified it; Prosecution did not reply to the objection.",
            ],
        )
        self.assertIn("do not restate who agreed", captured["system"])
        self.assertIn("never more than four", captured["system"])
        self.assertIn(
            "Findings the prosecution rebuttal did not reply to: 2, 3.", captured["user"]
        )
        self.assertIn("Defense objections with no prosecution rebuttal: 3.", captured["user"])

        captured.clear()
        full = ProsecutionRebuttal("prosecution", [
            ReplyFinding(n, "maintain", "Kept.", ["tx-1"]) for n in (1, 2, 3)
        ])
        generate_mediator_resolution(
            self.evidence, prosecution, self.defense, reply,
            rebuttal=full, text_generator=fake_generator,
        )
        self.assertNotIn("rebuttal did not reply to", captured["user"])

    def test_debate_record_reports_every_recorded_position(self):
        reply = DefenseReply("defense", [
            ReplyFinding(1, "qualify", "a", ["tx-1"]),
            ReplyFinding(2, "agree", "b", ["tx-1"]),
            ReplyFinding(3, "disagree", "c", ["tx-1"]),
        ])
        rebuttal = ProsecutionRebuttal("prosecution", [
            ReplyFinding(1, "revise", "d", ["tx-1"]),
            ReplyFinding(3, "withdraw", "e", ["tx-1"]),
            ReplyFinding(4, "maintain", "f", ["tx-1"]),
        ])
        response = DefenseReply("defense", [ReplyFinding(1, "agree", "g", ["tx-1"])])
        cases = {
            1: "Debate: Defense qualified it, then agreed in its final response; Prosecution revised it.",
            2: "Debate: Defense agreed; Prosecution did not reply.",
            3: "Debate: Defense disagreed; Prosecution withdrew it.",
            4: "Debate: Defense did not address it; Prosecution maintained it.",
            5: "Debate: Defense did not address it; Prosecution did not reply.",
        }
        for number, expected in cases.items():
            with self.subTest(finding=number):
                self.assertEqual(debate_record(number, reply, rebuttal, response), expected)
        final = DefenseReply("defense", [ReplyFinding(3, "qualify", "h", ["tx-1"])])
        self.assertEqual(
            debate_record(3, reply, rebuttal, final),
            "Debate: Defense disagreed, then qualified in its final response; Prosecution withdrew it.",
        )

    def _answer_for_one(self):
        return json.dumps({
            "agent": "mediator",
            "findings": [{
                "prosecution_finding": 1, "outcome": "supported",
                "assessment": "Recorded.", "evidence_ids": ["tx-1"], "open_questions": [],
            }],
            "open_questions": [],
            "summary": "The finding is supported. Nothing remains open.",
        })

    def test_mediated_entrypoint_keeps_debate_and_resolution_separate(self):
        debate = DebateResult(
            self.prosecution, self.defense, defense_reply=self.reply
        )
        context = CaseContext(alert_id="case-1", evidence=tuple(self.evidence))

        with (
            patch("clear.orchestrator.run_debate", return_value=debate) as run_debate,
            patch(
                "clear.orchestrator.create_mediator_resolution",
                return_value=self.resolution,
            ) as create_resolution,
        ):
            result = run_mediated_debate(context)

        run_debate.assert_called_once_with(context, text_generator=None)
        create_resolution.assert_called_once_with(
            context, debate, text_generator=None, rejected=None, investigation=ANY
        )
        self.assertIs(result.debate, debate)
        self.assertIs(result.mediation, self.resolution)

    def _mediate(self, *mediator_outputs):
        """Run the mediated entry point with the given mediator answers in order."""
        debate = DebateResult(
            self.prosecution, self.defense, defense_reply=self.reply,
            rounds_completed=2, stop_reason="no_pending_objections",
        )
        context = CaseContext(alert_id="case-1", evidence=tuple(self.evidence))
        with (
            patch("clear.orchestrator.run_debate", return_value=debate),
            patch(
                "clear.orchestrator.create_mediator_resolution",
                side_effect=list(mediator_outputs),
            ) as create_resolution,
        ):
            result = run_mediated_debate(context)
        return debate, result, create_resolution

    def test_rejected_assessment_is_tried_once_more(self):
        # The first answer skips prosecution finding 1, so validation rejects it.
        skipped = MediatorResolution("mediator", [])

        debate, result, create_resolution = self._mediate(skipped, self.resolution)

        self.assertEqual(create_resolution.call_count, 2)
        self.assertIs(result.debate, debate)
        self.assertIs(result.mediation, self.resolution)
        self.assertIsNone(result.debate.failed_stage)

    def test_summary_outside_two_to_four_sentences_is_retried(self):
        # Validation run 3519372 v5 returned "x"; run 3271585 returned five sentences.
        for summary in ("x", "One. Two. Three. Four. Five."):
            with self.subTest(summary=summary):
                bad = replace(self.resolution, summary=summary)
                with self.assertRaisesRegex(ValueError, "two to four sentences"):
                    validate_mediation(
                        bad, self.prosecution, self.defense, self.reply, self.evidence
                    )
                _, result, create_resolution = self._mediate(bad, self.resolution)
                self.assertEqual(create_resolution.call_count, 2)
                self.assertIs(result.mediation, self.resolution)

    def test_schema_requires_one_named_entry_per_finding(self):
        # Test run 4208632 v2 closed a findings list after 1 of 3. Named, required
        # keys leave the model no way to stop early.
        findings = mediation_json_schema(3)["properties"]["findings"]

        self.assertEqual(findings["required"], ["finding_1", "finding_2", "finding_3"])
        self.assertFalse(findings["additionalProperties"])
        entry = findings["properties"]["finding_2"]
        self.assertNotIn("prosecution_finding", entry["properties"])
        self.assertNotIn("prosecution_finding", entry["required"])
        self.assertIn("summary", mediation_json_schema(3)["required"])

    def test_model_answer_with_named_findings_becomes_the_numbered_list(self):
        prosecution = replace(self.prosecution, findings=self.prosecution.findings * 3)
        item = {"outcome": "inconclusive", "assessment": "Not resolved.",
                "evidence_ids": ["E1"], "open_questions": ["What would resolve it?"]}
        answer = json.dumps({
            "agent": "mediator",
            "findings": {f"finding_{n}": item for n in (1, 2, 3)},
            "open_questions": [],
            "summary": "The findings stay open. More records are needed.",
        })

        with patch("clear.llm._generate_text", return_value=answer) as generate:
            resolution = generate_mediator_resolution(
                self.evidence, prosecution, self.defense, self.reply
            )

        schema = generate.call_args.kwargs["json_schema"]
        self.assertEqual(
            schema["properties"]["findings"]["required"],
            ["finding_1", "finding_2", "finding_3"],
        )
        self.assertEqual([f.prosecution_finding for f in resolution.findings], [1, 2, 3])
        self.assertEqual(resolution.findings[2].evidence_ids, ["tx-1"])
        self.assertTrue(resolution.findings[1].debate.startswith("Debate: Defense did not"))

    def test_named_finding_keys_must_carry_a_finding_number(self):
        item = {"outcome": "supported", "assessment": "Recorded.",
                "evidence_ids": ["tx-1"], "open_questions": []}
        for findings in ({"finding_x": item}, {"first": item},
                         {"finding_1": {**item, "prosecution_finding": 1}}):
            with self.subTest(findings=list(findings)):
                answer = json.dumps({"agent": "mediator", "findings": findings,
                                     "open_questions": [], "summary": "One. Two."})
                with self.assertRaisesRegex(ValueError, "Mediator finding"):
                    generate_mediator_resolution(
                        self.evidence, self.prosecution, self.defense, self.reply,
                        text_generator=lambda system, user, answer=answer: answer,
                    )

    def test_retry_is_told_which_findings_the_first_answer_missed(self):
        # Test run 4208632 v2: both attempts assessed only finding 1 of 3, because
        # the retry resent the same prompt. The retry now names the gap.
        second = Finding("The amount was USD 5,000.", ["tx-1"])
        third = Finding("The model score is a signal.", ["tx-1"])
        prosecution = replace(self.prosecution, findings=[*self.prosecution.findings, second, third])
        complete = replace(self.resolution, findings=[
            replace(self.resolution.findings[0], prosecution_finding=number)
            for number in (1, 2, 3)
        ])
        debate = DebateResult(
            prosecution, self.defense, defense_reply=self.reply,
            rounds_completed=2, stop_reason="no_pending_objections",
        )
        context = CaseContext(alert_id="case-1", evidence=tuple(self.evidence))
        with (
            patch("clear.orchestrator.run_debate", return_value=debate),
            patch(
                "clear.orchestrator.create_mediator_resolution",
                side_effect=[self.resolution, complete],
            ) as create_resolution,
        ):
            result = run_mediated_debate(context)

        self.assertIs(result.mediation, complete)
        first, retry = create_resolution.call_args_list
        self.assertIsNone(first.kwargs["rejected"])
        self.assertEqual(
            retry.kwargs["rejected"],
            "mediation must assess every prosecution finding; missing: 2, 3.",
        )

    def test_prompt_names_every_finding_and_the_rejection_on_retry(self):
        prosecution = replace(self.prosecution, findings=self.prosecution.findings * 3)
        first = build_mediator_prompt(prosecution, self.defense, self.reply, "[]")
        retry = build_mediator_prompt(
            prosecution, self.defense, self.reply, "[]",
            rejected="mediation must assess every prosecution finding; missing: 2, 3.",
        )

        self.assertIn("Assess findings 1, 2 and 3, one item each.", first)
        self.assertNotIn("previous answer", first)
        self.assertTrue(retry.endswith(
            "Your previous answer was rejected: mediation must assess every prosecution "
            "finding; missing: 2, 3. Answer again in full, with one mediation finding "
            "for each of findings 1, 2 and 3, then the case-level open_questions and summary."
        ))

    def test_mediator_failing_twice_keeps_the_debate(self):
        debate, result, create_resolution = self._mediate(
            MediatorResolution("mediator", []), RuntimeError("provider failed")
        )

        self.assertEqual(create_resolution.call_count, 2)
        self.assertIsNone(result.mediation)
        self.assertEqual(result.debate.failed_stage, "mediator")
        # The valid debate is kept as it was, so the paid turns are not lost.
        self.assertEqual(result.debate.prosecution, debate.prosecution)
        self.assertEqual(result.debate.defense_reply, debate.defense_reply)
        self.assertEqual(result.debate.stop_reason, "no_pending_objections")


if __name__ == "__main__":
    unittest.main()
