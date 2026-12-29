"""Check official AML source registration and local passage retrieval."""  # Describe the regulation-retrieval tests.

import unittest  # Use the standard-library test runner.
from datetime import date  # Supply explicit dates for temporal retrieval checks.

from agents.reference_cases.show_simulated_debate import _legal_context  # Check the demo's law-evidence setup.
from agents.reference_cases import build_reference_context  # Build the synthetic case without provider calls.
from agents.regulation_retriever import DOCUMENTS, _text_blocks, retrieve_regulations


class RegulationRetrieverTests(unittest.TestCase):  # Group checks for the local legal corpus.
    def test_wrapped_clause_keeps_its_purpose_and_source(self):
        # A PDF line break used to cut this clause off at "for the purpose".
        result = retrieve_regulations(
            "conversion transfer property derived criminal activity concealing disguising illicit origin",
            case_date=date(2022, 9, 7),
        )
        clause = next(p for p in result.passages if p.document_key == "eu_2018_1673"
                      and p.article.startswith("Article 3, paragraph 1, points (a) to (c)"))
        self.assertIn("for the purpose of concealing or disguising", clause.text)
        self.assertIn("consequences of that person’s action; (b)", clause.text)
        self.assertTrue(clause.text.endswith("was derived from criminal activity."))

    def test_wrapped_text_stops_at_boundaries(self):
        blocks = _text_blocks(
            "(a) first\ncontinued\n(b) second\n--- PAGE 2 ---\nnext page\n"
            "1. third\nArticle 4\nnew article\n(c) fourth;\nseparate sentence"
        )
        self.assertEqual(blocks, [
            "(a) first continued", "(b) second", "--- PAGE 2 ---", "next page",
            "1. third", "Article 4", "new article", "(c) fourth;", "separate sentence",
        ])

    def test_AMLR_is_registered_with_official_source_and_application_dates(self):  # Verify the AMLR source metadata.
        source = next(document for document in DOCUMENTS if document["key"] == "eu_2024_1624")  # Select the AMLR entry.
        self.assertIn("32024R1624", source["url"])  # Confirm the citation points to EUR-Lex CELEX 32024R1624.
        self.assertIn("2027-07-10", source["applies_from"])  # Preserve its general application date.
        self.assertEqual(source["html"], "regulation_eu_2024_1624_amlr.html")  # Keep its local filename explicit.

    def test_search_retrieves_AMLR_article_69_from_the_local_corpus(self):  # Verify the AMLR reporting passage is searchable offline.
        result = retrieve_regulations(  # Search the local legislation corpus without network access.
            "obliged entity suspects reasonable grounds report FIU criminal activity proceeds funds",  # Query Article 69 reporting terms.
            max_results=10,  # Allow the AMLR result to appear alongside related acts.
        )  # Finish the local legal search.
        passage = next(  # Select the retrieved AMLR reporting provision.
            item for item in result.passages if item.document_key == "eu_2024_1624" and item.article.replace("\xa0", " ").startswith("Article 69")  # Match the source key and article heading.
        )  # Finish selecting the retrieved passage.
        self.assertIn("reasonable grounds to suspect", passage.text)  # Confirm the official passage contains the reporting threshold.
        self.assertIn("2027-07-10", passage.applies_from)  # Confirm future applicability remains attached to the passage.
        self.assertIn("32024R1624", passage.url)  # Confirm the passage cites the AMLR's official EUR-Lex URL.

    def test_search_excludes_sources_published_after_the_case_date(self):
        result = retrieve_regulations(
            "obliged entity suspects reasonable grounds report FIU criminal activity proceeds funds",
            max_results=10,
            case_date=date(2022, 9, 8),
        )
        document_keys = {passage.document_key for passage in result.passages}

        self.assertIn("eu_2015_849_2021", document_keys)
        self.assertNotIn("eu_2024_1624", document_keys)
        self.assertNotIn("eu_2015_849", document_keys)
        self.assertNotIn("eba_gl_2021_02_2023_03", document_keys)
        self.assertIn("eu_2024_1624 (source version post-dates the case)", result.coverage_note)

    def test_search_excludes_regulations_not_generally_applicable_by_case_date(self):
        result = retrieve_regulations(
            "obliged entity suspects reasonable grounds report FIU criminal activity proceeds funds",
            max_results=10,
            case_date=date(2025, 3, 1),
        )

        self.assertNotIn("eu_2024_1624", {passage.document_key for passage in result.passages})
        self.assertIn("eu_2024_1624 (general application begins after the case date)", result.coverage_note)

    def test_simulated_case_receives_only_case_date_eligible_law(self):  # Verify legal passages are attached before debate orchestration.
        base_context = build_reference_context("01_concentrated_transfers")  # Load the fictional 2022 case.
        context, passages, legal_ids = _legal_context(base_context)  # Attach retrieved law and its applicability metadata.
        regulation_ids = {item.id for item in context.evidence if item.source == "regulation"}  # Collect legal evidence IDs in the case.
        self.assertTrue(regulation_ids)  # Require legal passages to be present.
        self.assertIn(legal_ids["historical_reporting"], regulation_ids)  # Include the 2021 AML Directive reporting rule.
        self.assertIn(legal_ids["historical_definition"], regulation_ids)
        self.assertEqual(regulation_ids, {passage.evidence_id for passage in passages})
        self.assertEqual(len(passages), 2)
        self.assertNotIn("eu_2024_1624", {passage.document_key for passage in passages})
        scope = next(item for item in context.evidence if item.id == legal_ids["scope"])  # Find the case's temporal-scope note.
        self.assertIn("dated 2022-09-08", scope.description)
        self.assertIn("are excluded from the legal evidence", scope.description)


if __name__ == "__main__":  # Support running this test module directly.
    unittest.main()  # Execute the regulation-retrieval checks.
