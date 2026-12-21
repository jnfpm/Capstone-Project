"""Exercise the offline scorer with tiny invented logs, without saved runs or API keys."""

import unittest

from agents.evaluation.score_evaluation import EXPECTED, score_label, score_review


def sample():
    # The same two facts can be cited together or split across findings.
    return {
        "case": "ibm-val-3254461", "agent": "defense",
        "steps": [{"type": "tool", "name": "get_transaction_history", "ids": ["a", "b"]}],
        "evidence": [
            {"id": "a", "source": "transaction", "reference": "tx1", "description": "Amount Paid: 0.077928"},
            {"id": "b", "source": "transaction", "reference": "tx1", "description": "Payment Currency: Bitcoin"},
        ],
        "report": {"agent": "defense", "findings": [
            {"claim": "Sent 0.077928 BTC.", "evidence_ids": ["a", "b"]},
        ]},
    }


class ScoreTests(unittest.TestCase):
    def test_expectations_have_checks_for_every_report_case(self):
        self.assertEqual(len(EXPECTED), 15)
        self.assertEqual(EXPECTED["05_empty_evidence"]["check"], "offline")
        for case, spec in EXPECTED.items():
            if spec["check"] == "offline":
                continue
            with self.subTest(case=case):
                result = score_review(dict(sample(), case=case))
                self.assertEqual(list(result["categories"]), [
                    "Tool Usage", "Evidence Coverage", "Citation Completeness", "Expected Findings",
                ])
                for checks in result["categories"].values():
                    self.assertTrue(checks)

    def test_same_transaction_and_finding_required(self):
        row = sample()
        key = "states and cites the BTC alert"
        self.assertTrue(score_review(row)["categories"]["Evidence Coverage"][key])
        row["evidence"][1]["reference"] = "tx2"
        self.assertFalse(score_review(row)["categories"]["Evidence Coverage"][key])
        row["evidence"][1]["reference"] = "tx1"
        row["report"]["findings"].append({"claim": "Also 0.077928 Bitcoin.", "evidence_ids": ["a"]})
        self.assertFalse(score_review(row)["categories"]["Evidence Coverage"][key])

    def test_unmentioned_pairs_are_not_scored(self):
        categories = score_review(sample())["categories"]
        self.assertIsNone(categories["Citation Completeness"]["pair mentions cite at least two relevant timestamps"])
        self.assertFalse(categories["Evidence Coverage"]["cites four repeats of both amounts from one source"])

    def test_failed_tool_is_not_a_success(self):
        row = sample()
        row["steps"][0]["error"] = "Unavailable"
        self.assertFalse(score_review(row)["categories"]["Tool Usage"]["get_transaction_history"])
        del row["steps"]
        self.assertIn("failure", score_review(row))

    def test_unknown_id_or_wrong_role_invalidates_report(self):
        row = sample()
        row["agent"] = "prosecution"
        self.assertIn("failure", score_review(row))
        row = sample()
        row["report"]["findings"][0]["evidence_ids"] = ["unknown"]
        self.assertIn("failure", score_review(row))

    def test_failed_attempt_is_separate(self):
        row = {"case": "ibm-val-3254461", "failure": "ChatAgentError"}
        self.assertEqual(score_review(row), {"failure": "ChatAgentError"})

    def test_monthly_interval_can_be_expressed_in_days(self):
        row = sample()
        row["case"] = "02_regular_payments"
        row["report"]["findings"][0]["claim"] = "The payments were 31 days apart."
        categories = score_review(row)["categories"]
        self.assertTrue(categories["Expected Findings"]["mentions monthly timing or interval"])
        self.assertFalse(categories["Evidence Coverage"]["three dated USD 1200 payments"])

    def test_percentage_uses_only_applicable_checks(self):
        self.assertEqual(score_label([True, True, None, False]), "2/3 (66.7%)")
        self.assertEqual(score_label([None]), "N/A")

    def test_legal_and_window_dates_can_be_supported_without_transactions(self):
        row = sample()
        row["evidence"] = [
            dict(id="a", source="regulation", reference="Law version 2021-06-30", description="Rule"),
            dict(id="b", source="case_record", reference="History", description="From 2022-08-31"),
        ]
        finding = row["report"]["findings"][0]
        finding["claim"] = "Law dated 2021-06-30. History since 2022-08-31."
        key = "explicit dates cited locally"
        self.assertTrue(score_review(row)["categories"]["Citation Completeness"][key])
        finding["evidence_ids"] = ["a"]
        self.assertFalse(score_review(row)["categories"]["Citation Completeness"][key])

    def test_mention_does_not_replace_evidence(self):
        row = sample()
        row["case"] = "ibm-val-3271585"
        row["report"]["findings"][0]["claim"] = "Four different recipients."
        groups = score_review(row)["categories"]
        self.assertTrue(groups["Expected Findings"]["mentions four recipients"])
        self.assertFalse(groups["Evidence Coverage"]["four earlier recipients with dates"])

    def test_sar_requires_the_saudi_riyal_citation(self):
        row = sample()
        row["case"] = "ibm-val-3519372"
        row["evidence"][0]["description"] = "Amount Paid: 70422.21"
        row["evidence"][1]["description"] = "Payment Currency: Saudi Riyal"
        finding = row["report"]["findings"][0]
        key = "original amounts cite amount and currency locally"
        for wording in ("SAR 70,422.21", "70422.21 SAR", "70,422.21 Saudi Riyals"):
            with self.subTest(wording=wording):
                finding["claim"] = f"Sent {wording}."
                finding["evidence_ids"] = ["a", "b"]
                self.assertIs(score_review(row)["categories"]["Citation Completeness"][key], True)
                # Missing currency evidence must fail instead of being skipped as N/A.
                finding["evidence_ids"] = ["a"]
                self.assertIs(score_review(row)["categories"]["Citation Completeness"][key], False)

    def test_amount_check_also_works_outside_bitcoin(self):
        row = sample()
        row["case"] = "ibm-val-3654766"
        row["evidence"][0]["description"] = "Amount Paid: 83800.88"
        row["evidence"][1]["description"] = "Payment Currency: Mexican Peso"
        finding = row["report"]["findings"][0]
        finding["claim"] = "Received MXN 83,800.88."
        key = "original amounts cite amount and currency locally"
        self.assertTrue(score_review(row)["categories"]["Citation Completeness"][key])
        finding["evidence_ids"] = ["a"]
        self.assertFalse(score_review(row)["categories"]["Citation Completeness"][key])
