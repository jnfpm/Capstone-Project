"""Run small, offline benchmarks for legal passage retrieval.

Two parts: six seed queries with an expected article, and 102 questions with the text that
answers them, each searched as the analyst typed it and as a chat assistant searched for it.
"""

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from textwrap import fill

from agents.regulation_retriever import RegulationPassage, retrieve_regulations

TOP_K = 5
QUESTIONS_PATH = Path(__file__).with_name("retrieval_questions.json")


@dataclass(frozen=True)
class ExpectedReference:
    document_key: str
    article_prefix: str


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    query: str
    case_date: date
    expected: ExpectedReference


@dataclass(frozen=True)
class CaseResult:
    case: BenchmarkCase
    passages: tuple[RegulationPassage, ...]
    target_rank: int | None


# Seed references are drawn from the local official corpus and existing
# reference-case setup. A legal reviewer should confirm relevance before these
# labels are used as authoritative ground truth.
BENCHMARK_CASES = (
    BenchmarkCase(
        name="suspicious reporting",
        query="obliged entity suspects reasonable grounds report FIU criminal activity proceeds funds",
        case_date=date(2022, 9, 8),
        expected=ExpectedReference("eu_2015_849_2021", "Article 33"),
    ),
    BenchmarkCase(
        name="customer due diligence",
        query="identify the customer and beneficial owner and verify their identity before establishing business relationship",
        case_date=date(2022, 9, 8),
        expected=ExpectedReference("eu_2015_849_2021", "Article 13"),
    ),
    BenchmarkCase(
        name="ongoing monitoring",
        query="ongoing monitoring of customer transactions and scrutiny consistent with customer risk profile",
        case_date=date(2022, 9, 8),
        expected=ExpectedReference("eu_2015_849_2021", "Article 13"),
    ),
    BenchmarkCase(
        name="record retention",
        query="retain transaction records and customer due diligence documents after ending a business relationship",
        case_date=date(2022, 9, 8),
        expected=ExpectedReference("eu_2015_849_2021", "Article 40"),
    ),
    BenchmarkCase(
        name="transfer information",
        query="payer name account number and payee name account number must be included with transfer of funds",
        case_date=date(2025, 3, 1),
        expected=ExpectedReference("eu_2023_1113", "Article 4"),
    ),
    BenchmarkCase(
        name="criminal offence",
        query="When is transfer or conversion of property knowing it is proceeds of crime a money laundering offence?",
        case_date=date(2022, 9, 8),
        expected=ExpectedReference("eu_2018_1673", "Article 3"),
    ),
)


def _article_matches(actual: str, expected_prefix: str) -> bool:
    normalized_actual = " ".join(actual.replace("\xa0", " ").split()).casefold()
    normalized_prefix = " ".join(expected_prefix.split()).casefold()
    return normalized_actual == normalized_prefix or normalized_actual.startswith(
        (f"{normalized_prefix},", f"{normalized_prefix} (part ")
    )


def expected_target_rank(
    passages: tuple[RegulationPassage, ...], expected: ExpectedReference
) -> int | None:
    """Return the one-based rank for an expected source/article pair."""
    for rank, passage in enumerate(passages, start=1):
        if (
            passage.document_key == expected.document_key
            and _article_matches(passage.article, expected.article_prefix)
        ):
            return rank
    return None


def evaluate_case(
    case: BenchmarkCase, *, top_k: int = TOP_K, mode: str | None = None
) -> CaseResult:
    result = retrieve_regulations(
        case.query,
        max_results=top_k,
        case_date=case.case_date,
        mode=mode,
    )
    return CaseResult(
        case=case,
        passages=result.passages,
        target_rank=expected_target_rank(result.passages, case.expected),
    )


def run_benchmark(mode: str | None = None) -> tuple[CaseResult, ...]:
    """Print per-query ranking and aggregate Hit@k and MRR@k."""
    results = tuple(evaluate_case(case, mode=mode) for case in BENCHMARK_CASES)
    hits = sum(result.target_rank is not None for result in results)
    reciprocal_ranks = sum(
        1 / result.target_rank if result.target_rank is not None else 0
        for result in results
    )
    mrr = reciprocal_ranks / len(results)

    print("OFFLINE REGULATION RETRIEVAL SEED BENCHMARK")
    print(f"API calls: none | local corpus | Hit@{TOP_K} and MRR@{TOP_K}")
    for result in results:
        expected = result.case.expected
        rank_text = (
            str(result.target_rank) if result.target_rank is not None else "not in top 5"
        )
        print(f"\n{result.case.name}: expected rank {rank_text}")
        print(f"Query: {result.case.query}")
        print(
            f"Expected: {expected.document_key} | {expected.article_prefix} "
            f"| case date {result.case.case_date.isoformat()}"
        )
        for rank, passage in enumerate(result.passages, start=1):
            print(
                f"  {rank}. {passage.document_key} | {passage.article} "
                f"| score {passage.score} | {passage.temporal_status}"
            )
            print(
                fill(
                    passage.text,
                    width=88,
                    initial_indent="     Excerpt: ",
                    subsequent_indent="              ",
                )
            )

    print(f"\nHit@{TOP_K}: {hits}/{len(results)} ({hits / len(results):.1%})")
    print(f"MRR@{TOP_K}: {mrr:.4f}")
    print(
        "Limit: six seed queries with provisional article targets. "
        "These results do not establish legal applicability or retrieval quality "
        "on a representative case set; have a qualified reviewer validate the targets."
    )
    return results


def has_answer(
    passages: Iterable[RegulationPassage], answers: Sequence[dict[str, str]]
) -> bool:
    """Whether a passage holds the text of an answer, under the right article."""

    def plain(text: str) -> str:
        return " ".join(text.split()).casefold()

    return any(
        passage.document_key == answer["document"]
        and _article_matches(passage.article, answer["article"])
        and plain(answer["text"]) in plain(passage.text)
        for passage in passages
        for answer in answers
    )


def run_questions(mode: str | None = None) -> dict[tuple[str, str], list[bool]]:
    """Print for how many questions the search tool returns the text of the answer."""
    found: dict[tuple[str, str], list[bool]] = {}
    for topic in json.loads(QUESTIONS_PATH.read_text(encoding="utf-8")):
        case_date = date.fromisoformat(topic["case_date"])
        for style, question in topic["queries"].items():
            for way, queries in (
                ("as typed", [question]),
                ("assistant", topic["assistant_searches"][style]),
            ):
                results = [
                    retrieve_regulations(query, case_date=case_date, mode=mode) for query in queries
                ]
                for result in results:  # Do not report keyword scores as hybrid.
                    if "could not run" in result.coverage_note:
                        raise SystemExit(result.coverage_note)
                passages = [passage for result in results for passage in result.passages]
                found.setdefault((topic["set"], way), []).append(
                    has_answer(passages, topic["answers"])
                )

    print("\nQUESTIONS: the text of the answer is among the passages returned")
    for (name, way), hits in found.items():
        print(f"{name:10} {way:9} {sum(hits)}/{len(hits)}")
    print("Limit: AI reviewers wrote the questions, the answers and the searches; no lawyer did.")
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("keyword", "hybrid"), default="keyword")
    options = parser.parse_args()
    run_benchmark(options.mode)
    run_questions(options.mode)
