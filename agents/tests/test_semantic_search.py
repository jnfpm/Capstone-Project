"""Check semantic search. The first classes use a stand-in for the model and always run; the
last one uses the real model and is skipped where it is not installed. No test uses the internet."""

import hashlib
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import date
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from agents import config, regulation_retriever, semantic_search
from agents.evaluate_regulation_retrieval import has_answer
from agents.regulation_retriever import (
    _join_rankings,
    retrieve_regulations,
    searchable_texts,
)
from agents.semantic_search import SemanticSearchUnavailable, similarities
from agents.service import DEFAULT_FEATURES_DIR, build_alert_case

ALERT_DATE = date(2022, 9, 8)
QUERY = "suspicious transaction reporting"


def _fake_embed(text):
    """A repeatable vector for a text. It has no meaning, which these tests do not need."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4])
    vector = np.random.default_rng(seed).normal(size=semantic_search.VECTOR_SIZE)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


class FakeModelTests(unittest.TestCase):
    """Every test has an empty model folder and starts with nothing in memory."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.embed = self._patch(semantic_search, "_embed", side_effect=_fake_embed)
        self._patch(semantic_search, "MODEL_DIR", new=self.folder)
        self._forget()
        self.addCleanup(self._forget)

    def _patch(self, *args, **kwargs):
        patcher = patch.object(*args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _forget(self):
        semantic_search._vectors.cache_clear()
        semantic_search._model.cache_clear()


class JoinTests(FakeModelTests):
    def test_a_passage_high_in_both_rankings_comes_first(self):
        a, b, c, d = [({"key": key}, "Article 1", key, key) for key in "abcd"]
        # a: 1/11 + 1/13, b: 1/12 + 1/11, c: 1/13, d: 1/12
        self.assertEqual(_join_rankings([a, b, c], [b, d, a]), [b, a, d, c])

    def test_first_in_one_ranking_against_lower_in_both(self):
        rows = [({"key": f"{number:02}"}, "Article 1", "", "") for number in range(40)]
        first, both = rows[0], rows[1]
        for place, winner in ((8, both), (15, first)):  # 1/11 against 2/18, then 2/25.
            with self.subTest(place):
                keyword = [first, *rows[2 : place], both]
                semantic = [*rows[20 : 19 + place], both]
                order = _join_rankings(keyword, semantic)
                self.assertIs(min(first, both, key=order.index), winner)

    def test_a_similar_passage_is_found_without_a_shared_word(self):
        with patch.object(semantic_search, "similarities") as fake:
            fake.side_effect = lambda _, texts: [
                0.9 if "in good faith" in text and "obliged entity" in text else 0.1
                for text in texts
            ]
            keyword = retrieve_regulations("xyzzy", case_date=ALERT_DATE, mode="keyword")
            hybrid = retrieve_regulations("xyzzy", case_date=ALERT_DATE, mode="hybrid")
        self.assertEqual(keyword.passages, ())
        passage = next(p for p in hybrid.passages if p.article == "Article 37")
        self.assertIn("in good faith", passage.text)
        self.assertEqual(passage.score, 0)
        self.assertRegex(passage.matched_by, r"^semantic \d$")

    def test_passages_that_are_not_similar_are_left_out(self):
        below = regulation_retriever.MIN_SIMILARITY - 0.01
        with patch.object(semantic_search, "similarities", side_effect=lambda _, t: [below] * len(t)):
            result = retrieve_regulations("xyzzy", case_date=ALERT_DATE, mode="hybrid")
        self.assertEqual(result.passages, ())
        self.assertIn("No eligible passages", result.coverage_note)

    def test_only_laws_for_the_case_date_are_compared(self):
        with patch.object(semantic_search, "similarities", side_effect=lambda _, t: [0.9] * len(t)):
            result = retrieve_regulations(QUERY, case_date=ALERT_DATE, mode="hybrid", max_results=10)
        keys = [passage.document_key for passage in result.passages]
        self.assertLessEqual(set(keys), {"eu_2015_849_2021", "eu_2018_1673"})

    def test_how_it_was_found_is_not_part_of_the_evidence(self):
        keyword = retrieve_regulations(QUERY, case_date=ALERT_DATE, mode="keyword").passages
        hybrid = retrieve_regulations(QUERY, case_date=ALERT_DATE, mode="hybrid", max_results=10)
        found = {p.evidence_id: p for p in hybrid.passages}
        shared = [p for p in keyword if p.evidence_id in found]
        self.assertTrue(shared)
        for passage in shared:
            self.assertEqual(passage.as_evidence(), found[passage.evidence_id].as_evidence())
            self.assertEqual(passage.matched_by, "")
            self.assertIn("keyword", found[passage.evidence_id].matched_by)


class FallbackTests(FakeModelTests):
    def _assert_keyword_search_and_a_note(self, reason):
        keyword = retrieve_regulations(QUERY, case_date=ALERT_DATE, mode="keyword")
        hybrid = retrieve_regulations(QUERY, case_date=ALERT_DATE, mode="hybrid")
        self.assertTrue(keyword.passages)
        self.assertEqual(hybrid.passages, keyword.passages)
        self.assertIn("Semantic search could not run", hybrid.coverage_note)
        self.assertIn(reason, hybrid.coverage_note)
        self.assertNotIn("Semantic", keyword.coverage_note)

    def test_an_error_while_the_model_runs(self):
        self.embed.side_effect = RuntimeError("bad node")
        self._assert_keyword_search_and_a_note("bad node")

    def test_an_error_without_a_message(self):
        self.embed.side_effect = MemoryError()
        self._assert_keyword_search_and_a_note("MemoryError")

    def test_a_missing_package(self):
        self.embed.side_effect = lambda _: semantic_search._model()
        with patch.dict("sys.modules", {"onnxruntime": None}):
            self._assert_keyword_search_and_a_note("onnxruntime")

    def test_missing_and_damaged_files_are_refused(self):
        for name in semantic_search.MODEL_FILES:
            with self.subTest(name):
                with self.assertRaisesRegex(FileNotFoundError, "python -m agents.semantic_search"):
                    semantic_search._checked_bytes(name)
                (self.folder / name).write_bytes(b"something else")
                with self.assertRaisesRegex(ValueError, "damaged"):
                    semantic_search._checked_bytes(name)

    def test_an_alert_gets_the_same_law_with_and_without_the_model(self):
        row_id = int(pd.read_parquet(DEFAULT_FEATURES_DIR / "alerts.parquet")["row_id"].iloc[0])
        contexts = []
        for setting in ("keyword", "hybrid"):
            with patch.object(config, "REGULATION_SEARCH", setting):
                case = build_alert_case(row_id, store=None, related_transactions=[])
            contexts.append(case.context.evidence)
        self.assertEqual(contexts[0], contexts[1])
        self.embed.assert_not_called()

    def test_the_setting_is_used_and_may_be_empty(self):
        with patch.object(config, "REGULATION_SEARCH", "hybrid"):
            result = retrieve_regulations(QUERY, case_date=ALERT_DATE)
        self.assertTrue(all(passage.matched_by for passage in result.passages))
        for value, expected in (("", "keyword\n"), (" Hybrid ", "hybrid\n"), ("hybird", "")):
            with self.subTest(value):
                run = subprocess.run(
                    [sys.executable, "-c", "from agents import config; print(config.REGULATION_SEARCH)"],
                    cwd=config.ROOT,
                    env={**os.environ, "REGULATION_SEARCH": value},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual((run.stdout, run.returncode), (expected, 0 if expected else 1))

    def test_an_unknown_mode_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            retrieve_regulations(QUERY, mode="hybird")


class SavedVectorsTests(FakeModelTests):
    TEXTS = ("first passage", "second passage")

    def setUp(self):
        super().setUp()
        with patch.object(regulation_retriever, "searchable_texts", return_value=self.TEXTS):
            self.assertEqual(semantic_search.save_vectors(), 2)
        self.path = self.folder / semantic_search.VECTORS_FILE
        self.expected = similarities("question", self.TEXTS)
        self._forget()
        self.embed.reset_mock()

    def _change(self, **changes):
        with np.load(self.path) as saved:
            arrays = {**saved, **changes}
        np.savez_compressed(self.path, **arrays)

    def test_saved_passages_are_not_computed_again(self):
        self.assertEqual(similarities("question", self.TEXTS), self.expected)
        self.assertEqual([call.args for call in self.embed.call_args_list], [("question",)])

    def test_a_new_passage_is_computed_once(self):
        for _ in range(2):
            similarities("question", [*self.TEXTS, "new passage"])
        texts = [call.args[0] for call in self.embed.call_args_list]
        self.assertEqual(texts, ["question", "new passage", "question"])

    def test_a_file_that_cannot_be_trusted_is_computed_again(self):
        good = self.path.read_bytes()
        wrong = np.zeros((2, semantic_search.VECTOR_SIZE), dtype=np.float32)
        damages = {
            "missing": self.path.unlink,
            "empty": lambda: self.path.write_bytes(b""),
            "cut short": lambda: self.path.write_bytes(good[: len(good) // 2]),
            "not an archive": lambda: self.path.write_bytes(b"x" * 500),
            "another model": lambda: self._change(model_id=np.array("other"), vectors=wrong),
            "another size": lambda: self._change(vectors=wrong[:, :10]),
            "too few": lambda: self._change(vectors=wrong[:1]),
            "not numbers": lambda: self._change(vectors=np.full_like(wrong, np.nan)),
        }
        for name, damage in damages.items():
            with self.subTest(name):
                self.path.write_bytes(good)
                damage()
                self._forget()
                self.assertEqual(similarities("question", self.TEXTS), self.expected)


class DownloadTests(FakeModelTests):
    """The download itself, from a server on this computer."""

    CONTENT = b"the model"

    def setUp(self):
        super().setUp()
        served = tempfile.TemporaryDirectory()
        self.addCleanup(served.cleanup)
        (Path(served.name) / "model").write_bytes(self.CONTENT)
        self._patch(SimpleHTTPRequestHandler, "log_message")
        handler = partial(SimpleHTTPRequestHandler, directory=served.name)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_port}/model"
        self.sha256 = hashlib.sha256(self.CONTENT).hexdigest()

    def test_fetches_once_and_repairs_a_damaged_file(self):
        files = {"model": (self.url, self.sha256)}
        self.assertEqual(semantic_search.download_model(files), ["model"])
        self.assertEqual(semantic_search.download_model(files), [])
        (self.folder / "model").write_bytes(b"damaged")
        self.assertEqual(semantic_search.download_model(files), ["model"])
        self.assertEqual((self.folder / "model").read_bytes(), self.CONTENT)
        self.assertEqual([path.name for path in self.folder.iterdir()], ["model"])

    def test_an_unexpected_file_is_not_saved(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            semantic_search.download_model({"model": (self.url, "0" * 64)})
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_the_command_downloads_nothing_without_the_packages(self):
        with (
            patch.dict("sys.modules", {"onnxruntime": None}),
            patch.object(semantic_search, "download_model") as download,
            self.assertRaisesRegex(SystemExit, "uv sync --extra semantic"),
        ):
            semantic_search.main()
        download.assert_not_called()

    def test_the_command_explains_a_failed_download(self):
        files = {"model": (f"{self.url}-missing", self.sha256)}
        with (
            patch.dict("sys.modules", {"onnxruntime": Mock(), "tokenizers": Mock()}),
            patch.object(semantic_search, "download_model", partial(semantic_search.download_model, files)),
            self.assertRaisesRegex(SystemExit, "not set up: HTTP Error 404"),
        ):
            semantic_search.main()

    def test_the_addresses_are_fixed_versions(self):
        for url, sha256 in semantic_search.MODEL_FILES.values():
            self.assertRegex(url, r"^https://huggingface\.co/Xenova/all-MiniLM-L6-v2/resolve/[0-9a-f]{40}/")
            self.assertRegex(sha256, r"^[0-9a-f]{64}$")


def _model_is_installed():
    try:
        similarities("a", ["b"])
    except SemanticSearchUnavailable:
        return False
    return True


@pytest.mark.skipif(not _model_is_installed(), reason="the semantic model is not installed")
class RealModelTests(unittest.TestCase):
    def test_similar_meaning_scores_higher(self):
        related, unrelated = similarities(
            "Can I tell my client that I reported them?",
            ["The customer shall not be informed of the report.", "Bake the bread for an hour."],
        )
        self.assertGreater(related, unrelated + 0.2)

    def test_finds_a_rule_worded_differently_from_the_question(self):
        answer = [
            {"document": "eu_2015_849_2021", "article": "Article 14", "text": "terminate the business"}
        ]
        question = (
            "The client won't send us his ID papers. "
            "Do we have to close his account or block his payments?"
        )
        for mode, expected in (("keyword", False), ("hybrid", True)):
            with self.subTest(mode):
                result = retrieve_regulations(question, case_date=ALERT_DATE, mode=mode)
                self.assertEqual(has_answer(result.passages, answer), expected)

    def test_the_result_does_not_depend_on_the_saved_file(self):
        texts = searchable_texts()[::60]
        saved = similarities(QUERY, texts)
        with patch.object(semantic_search, "_vectors", return_value={}):
            computed = similarities(QUERY, texts)
        np.testing.assert_allclose(saved, computed, atol=0.0002)

    def test_searches_at_the_same_time_agree(self):
        expected = similarities(QUERY, ["a rule about reports"])
        results = []
        threads = [
            threading.Thread(
                target=lambda: results.append(similarities(QUERY, ["a rule about reports"]))
            )
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(results, [expected] * 8)
