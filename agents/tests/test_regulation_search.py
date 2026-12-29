"""Check how many passages a legal search returns, and what the agents are told about searching."""

import json
import unittest
from collections import Counter
from datetime import date
from types import SimpleNamespace

from agents.chat_tools import make_chat_tools
from agents.evaluate_regulation_retrieval import QUESTIONS_PATH, has_answer
from agents.investigation_tools import Investigation
from agents.prompts import LEGAL_QUERY_ADVICE
from agents.regulation_retriever import (
    DEFAULT_LEGISLATIONS_DIR,
    DOCUMENTS,
    _load_document_blocks,
    _passages,
    retrieve_regulations,
)


class LimitTests(unittest.TestCase):
    def _count(self, **limits):
        result = retrieve_regulations("report suspicion", case_date=date(2022, 9, 8), **limits)
        return Counter(passage.document_key for passage in result.passages)

    def test_a_search_returns_ten_passages_from_any_law(self):
        counts = self._count()
        self.assertEqual(sum(counts.values()), 10)
        self.assertGreater(max(counts.values()), 2)

    def test_the_limit_per_law_can_be_set(self):
        self.assertEqual(max(self._count(max_per_document=2).values()), 2)


class AdviceTests(unittest.TestCase):
    def test_both_search_tools_say_how_to_write_a_query(self):
        chat = make_chat_tools(None)
        reviewer = Investigation(SimpleNamespace(alert_id="1", evidence=())).tools()
        for tools in (chat, reviewer):
            tool = next(tool for tool in tools if tool.name == "search_regulations")
            self.assertIn(LEGAL_QUERY_ADVICE, tool.description)


class QuestionTests(unittest.TestCase):
    def test_every_answer_is_in_the_law_under_the_article_named(self):
        passages = [
            SimpleNamespace(document_key=document["key"], article=citation, text=text)
            for document in DOCUMENTS
            for citation, _, text in _passages(
                _load_document_blocks(document, DEFAULT_LEGISLATIONS_DIR)[0]
            )
        ]
        for topic in json.loads(QUESTIONS_PATH.read_text(encoding="utf-8")):
            for answer in topic["answers"]:
                with self.subTest(answer["text"]):
                    self.assertTrue(has_answer(passages, [answer]))

    def test_a_right_text_in_the_wrong_article_or_law_is_not_a_hit(self):
        answer = {"document": "law", "article": "Article 1", "text": "the  Rule"}
        for key, article, text, expected in (
            ("law", "Article 1, paragraph 2", "Here is the rule.", True),
            ("law", "Article 1 (part 2 of 2)", "Here is the rule.", True),
            ("law", "Article 12", "Here is the rule.", False),
            ("other", "Article 1", "Here is the rule.", False),
            ("law", "Article 1", "Another text.", False),
        ):
            with self.subTest(key=key, article=article, text=text):
                passage = SimpleNamespace(document_key=key, article=article, text=text)
                self.assertEqual(has_answer([passage], [answer]), expected)

    def test_the_search_does_not_get_worse(self):
        # A small part of `python -m agents.evaluate_regulation_retrieval`, which takes a minute.
        for topic in json.loads(QUESTIONS_PATH.read_text(encoding="utf-8")):
            if topic["set"] != "second set":
                continue
            with self.subTest(topic["queries"]["plain"]):
                passages = [
                    passage
                    for query in topic["assistant_searches"]["plain"]
                    for passage in retrieve_regulations(
                        query, case_date=date.fromisoformat(topic["case_date"])
                    ).passages
                ]
                self.assertTrue(has_answer(passages, topic["answers"]))


if __name__ == "__main__":
    unittest.main()
