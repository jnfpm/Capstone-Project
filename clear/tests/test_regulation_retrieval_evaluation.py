"""Tests for matching expected article references in the offline benchmark."""

import unittest
from types import SimpleNamespace

from clear.evaluation.evaluate_regulation_retrieval import (
    ExpectedReference,
    expected_target_rank,
)


class ExpectedTargetRankTests(unittest.TestCase):
    def test_matches_nonbreaking_spaces_and_article_paragraphs(self):
        passages = (
            SimpleNamespace(document_key="other", article="Article 4"),
            SimpleNamespace(
                document_key="eu_2023_1113",
                article="Article\u00a04, paragraph 3",
            ),
        )

        self.assertEqual(
            expected_target_rank(
                passages,
                ExpectedReference("eu_2023_1113", "Article 4"),
            ),
            2,
        )

    def test_does_not_confuse_adjacent_article_numbers(self):
        passages = (
            SimpleNamespace(document_key="eu_2023_1113", article="Article 40"),
        )

        self.assertIsNone(
            expected_target_rank(
                passages,
                ExpectedReference("eu_2023_1113", "Article 4"),
            )
        )


if __name__ == "__main__":
    unittest.main()
