"""Check that each legal passage is one whole provision, cited by its exact place in the law."""

import re
import unittest
from collections import Counter
from datetime import date

import pandas as pd

from agents.regulation_retriever import (
    DEFAULT_LEGISLATIONS_DIR,
    DOCUMENTS,
    MAX_PASSAGE_CHARS,
    _load_document_blocks,
    _passages,
    _tokens,
    retrieve_regulations,
)
from agents.service import DEFAULT_FEATURES_DIR, build_alert_case


def passages(*blocks):
    return [(citation, text) for citation, _, text in _passages(list(blocks))]


def corpus(key):
    """The (citation, title, text) of every passage of one document, with ordinary spaces."""
    document = next(item for item in DOCUMENTS if item["key"] == key)
    blocks, _ = _load_document_blocks(document, DEFAULT_LEGISLATIONS_DIR)
    return [tuple(" ".join(part.split()) for part in row) for row in _passages(blocks)]


class HeadingTests(unittest.TestCase):
    def test_a_cross_reference_is_not_a_heading(self):
        self.assertEqual(
            passages("Article 59", "Breaches of:", "Article 40 (record-keeping); and", "fines."),
            [("Article 59", "Breaches of: Article 40 (record-keeping); and fines.")],
        )

    def test_annexes_and_sections_end_the_article_before_them(self):
        self.assertEqual(
            passages("Article 1", "Rule.", "SECTION 2", "Topic", "Article 2", "Next.", "ANNEX I", "List."),
            [("Article 1", "Rule."), ("Article 2", "Next."), ("ANNEX I", "List.")],
        )

    def test_a_citation_has_ordinary_spaces(self):
        self.assertEqual(
            passages("Article\xa01", "Rule.", "ANNEX\xa0I", "List."),
            [("Article 1", "Rule."), ("ANNEX I", "List.")],
        )

    def test_an_article_quoted_with_the_same_number_is_an_insertion(self):
        self.assertEqual(
            passages("Article 3", "Amendment:", "Article 3", "New text of the other law."),
            [
                ("Article 3", "Amendment:"),
                ("Article 3, inserting Article 3", "New text of the other law."),
            ],
        )

    def test_an_article_number_in_an_annex_is_not_a_heading(self):
        self.assertEqual(
            passages("Article 1", "Rule.", "ANNEX I", "List.", "Article 7", "More."),
            [("Article 1", "Rule."), ("ANNEX I", "List. More.")],
        )

    def test_guidelines_are_headings_only_in_sequence(self):
        self.assertEqual(
            passages("Guideline 1: First", "One.", "Guideline 9: is mentioned here.", "Guideline 2: Second", "Two."),
            [("Guideline 1", "One. Guideline 9: is mentioned here."), ("Guideline 2", "Two.")],
        )

    def test_the_title_of_an_article_or_section_describes_its_passages(self):
        rows = _passages(["SECTION 5", "Disclosure", "Article 1", "Rule.", "Article 2", "Penalties", "1. Fines."])
        self.assertEqual([title for _, title, _ in rows], ["Disclosure", "Penalties"])


class WhatIsLeftOutTests(unittest.TestCase):
    def test_recitals_footnotes_signatures_and_tables(self):
        self.assertEqual(
            passages(
                "(1) A recital.", "Article 1", "Rule one.", "( 7 ) Directive 1", "Rule two.",
                "Done at Brussels, today.", "The President", "ANNEX I", "Correlation table", "Article 1", "Article 2(1)",
            ),
            [("Article 1", "Rule one. Rule two.")],
        )

    def test_a_footnote_in_a_pdf_runs_to_the_end_of_the_page(self):
        self.assertEqual(
            passages("--- PAGE 1 ---", "Article 1", "Start", "( 7 ) Directive", "p. 3).", "--- PAGE 2 ---", "end."),
            [("Article 1, PDF pages 1-2", "Start end.")],
        )

    def test_page_furniture_and_editor_marks(self):
        self.assertEqual(
            passages("--- PAGE 1 ---", "Article 1", "Start", "EN", "L 284/27", "12.11.2018", "end."),
            [("Article 1, PDF page 1", "Start end.")],
        )
        self.assertEqual(passages("Article 1", "▼M1", "►M5 Rule. ◄"), [("Article 1", "Rule.")])


class ParagraphAndPointTests(unittest.TestCase):
    def test_a_passage_is_a_paragraph_with_its_points(self):
        self.assertEqual(
            passages("Article 1", "1. When:", "(a)", "one;", "(b)", "two:", "(i)", "in;", "(c) three.", "2. Next.", "More."),
            [
                ("Article 1, paragraph 1, points (a) to (c)", "1. When: (a) one; (b) two: (i) in; (c) three."),
                ("Article 1, paragraph 2", "2. Next. More."),
            ],
        )

    def test_inserted_paragraphs_have_their_own_number(self):
        self.assertEqual(
            [label for label, _ in passages("Article 1", "3. Rule.", "3a. Inserted.", "10. Last.")],
            ["Article 1, paragraph 3", "Article 1, paragraph 3a", "Article 1, paragraph 10"],
        )

    def test_nested_points_keep_their_path(self):
        deep = "x" * 500
        labels = [label for label, _ in passages("Article 1", f"(a) {deep}:", f"(i) {deep};", f"(ii) {deep};", f"(b) {deep}.")]
        self.assertEqual(
            labels,
            ["Article 1, point (a)", "Article 1, point (a)(i)", "Article 1, point (a)(ii)", "Article 1, point (b)"],
        )

    def test_a_letter_i_after_h_is_a_letter(self):
        points = [f"({letter}) {letter * 500};" for letter in "hij"]
        self.assertEqual(
            [label for label, _ in passages("Article 1", *points)],
            ["Article 1, point (h)", "Article 1, point (i)", "Article 1, point (j)"],
        )

    def test_a_long_list_of_roman_points(self):
        points = [f"({number}) item;" for number in ("i", "xx", "xxi", "xxii")]
        self.assertEqual([text for _, text in passages("Article 1", *points)], [" ".join(points)])

    def test_a_line_that_continues_a_reference_is_not_a_paragraph_or_point(self):
        for text in ("(f) of Directive (EU) 2015/2366.", "(3) to (5) of Article 1.", "(low) threshold.", "10 Article 14(5)."):
            with self.subTest(text):
                self.assertEqual(passages("Article 1", text), [("Article 1", text)])

    def test_a_law_quoted_for_another_law_is_not_numbered_as_this_one(self):
        self.assertEqual(
            passages(
                "Article 38", "Directive 1 is amended as follows:", "(2) replaced:", "‘9. New.",
                "‘Article 19a", "1. Inserted rule.", ";", "(3) next.",
            ),
            [
                ("Article 38 (part 1 of 2)", "Directive 1 is amended as follows: (2) replaced: ‘9. New."),
                ("Article 38, inserting Article 19a, paragraph 1", "1. Inserted rule. ;"),
                ("Article 38 (part 2 of 2)", "(3) next."),
            ],
        )


class LongProvisionTests(unittest.TestCase):
    def test_every_part_of_a_list_repeats_its_introduction(self):
        points = [f"({letter}) {letter * 400};" for letter in "abcd"]
        rows = passages("Article 1", "1. It is forbidden to:", *points)
        self.assertEqual(
            [label for label, _ in rows],
            ["Article 1, paragraph 1, points (a) to (b)", "Article 1, paragraph 1, points (c) to (d)"],
        )
        self.assertTrue(rows[1][1].startswith("1. It is forbidden to: […] (c)"))
        self.assertTrue(all(len(text) <= MAX_PASSAGE_CHARS for _, text in rows))

    def test_a_sentence_after_a_list_says_so(self):
        rows = passages("Article 1", f"(a) {'a' * 800};", f"Unnumbered {'u' * 800}.")
        self.assertEqual([label for label, _ in rows], ["Article 1, point (a)", "Article 1, after point (a)"])

    def test_long_text_is_divided_between_sentences_and_nothing_is_lost(self):
        sentence = "Every word of the law must be shown somewhere. "
        rows = passages("Article 1", (sentence * 60).strip())
        self.assertEqual(rows[0][0], f"Article 1 (part 1 of {len(rows)})")
        self.assertEqual(" ".join(text for _, text in rows), (sentence * 60).strip())


LAST_ARTICLE = {
    "eu_2024_1624": 90, "eu_2023_1113": 40, "eu_2015_849_2021": 69, "eu_2015_849": 69, "eu_2018_1673": 16,
}


class CorpusTests(unittest.TestCase):
    def test_every_article_is_there(self):
        for key, last in LAST_ARTICLE.items():
            with self.subTest(key):
                found = {re.match(r"Article (\d+)", citation) for citation, _, _ in corpus(key)}
                self.assertEqual({int(match[1]) for match in found if match}, set(range(1, last + 1)))

    def test_citations_are_unique_and_passages_fit(self):
        for document in DOCUMENTS:
            with self.subTest(document["key"]):
                rows = corpus(document["key"])
                self.assertEqual([c for c, n in Counter(c for c, _, _ in rows).items() if n > 1], [])
                self.assertLessEqual(max(len(text) for _, _, text in rows), MAX_PASSAGE_CHARS)
                self.assertFalse([t for _, _, t in rows if re.search("[▼►◄\ue000-\uf8ff\u00ad]", t)])

    def test_guideline_paragraphs_match_their_printed_numbers(self):
        printed = [(c, re.match(r"(\d+)\.\d+\. ", text)) for c, _, text in corpus("eba_gl_2021_02_2023_03")]
        printed = [(citation, match) for citation, match in printed if match]
        self.assertGreater(len(printed), 300)
        for citation, match in printed:
            self.assertTrue(citation.startswith(f"Guideline {match[1]},"), citation)

    def test_known_rules_have_the_right_citation(self):
        examples = (
            ("eu_2015_849_2021", "Article 59, paragraph 3, point", "maximum administrative pecuniary sanctions of at least"),
            ("eu_2015_849_2021", "Article 14, paragraph 4", "obliged entity is unable to comply with the customer"),
            ("eu_2015_849_2021", "Article 31, paragraph 3a", "3a. Member States shall require"),
            ("eu_2015_849_2021", "ANNEX III, points (2)", "payment received from unknown or unassociated"),
            ("eu_2018_1673", "Article 3, paragraph 1, points (a) to (c)", "for the purpose of concealing or disguising"),
            ("eu_2023_1113", "Article 38, inserting Article 19a", "requiring additional information on the origin"),
        )
        for key, citation, words in examples:
            with self.subTest(citation):
                self.assertTrue([c for c, _, text in corpus(key) if c.startswith(citation) and words in text])


class SearchTests(unittest.TestCase):
    def test_word_endings_do_not_hide_a_rule(self):
        self.assertEqual(_tokens("suspicious prohibited reports"), _tokens("suspicion prohibition reporting"))
        self.assertNotEqual(_tokens("customer"), _tokens("custody"))

    def test_a_replaced_version_is_not_searched(self):
        def keys(day):
            result = retrieve_regulations("customer due diligence", case_date=day, max_results=10)
            return {p.document_key for p in result.passages}, result.coverage_note

        self.assertIn("eu_2015_849_2021", keys(date(2022, 9, 8))[0])
        later, note = keys(date(2025, 3, 1))
        self.assertIn("eu_2015_849", later)
        self.assertNotIn("eu_2015_849_2021", later)
        self.assertIn("eu_2015_849_2021 (replaced by the later version eu_2015_849)", note)

    def test_an_alert_gets_the_duties_to_examine_and_report(self):
        row_id = int(pd.read_parquet(DEFAULT_FEATURES_DIR / "alerts.parquet")["row_id"].iloc[0])
        case = build_alert_case(row_id, store=None, related_transactions=[])
        laws = [item for item in case.context.evidence if item.source == "regulation"]
        self.assertEqual(
            [law.reference.split("; ")[1] for law in laws],
            [
                "Article 18, paragraph 2, points (i) to (iv)",
                "Article 33, paragraph 1, points (a) to (b)",
                "Article 3, paragraph 2, PDF page 6",
                "Article 3, paragraph 1, points (a) to (c), PDF page 6",
            ],
        )

    def test_the_title_of_an_article_is_searched(self):
        # The title of Article 6 of the AMLR; its paragraphs do not use these words together.
        found = retrieve_regulations(
            "Exemptions for certain financial activities", case_date=date(2027, 12, 1)
        ).passages
        self.assertIn("Article 6", {passage.article.split(",")[0] for passage in found})


if __name__ == "__main__":
    unittest.main()
