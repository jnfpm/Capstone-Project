"""Search our saved copies of EU anti-money-laundering laws and guidelines.

This is a keyword search: it uses no AI and no internet. It finds the paragraphs that best
match the query and says where each one comes from. If we give it the date of the case, it
leaves out the laws that were too new to apply. It doesn't interpret the law.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_LEGISLATIONS_DIR = Path(__file__).resolve().parent / "legislations"
# Longer paragraphs are cut here, so the agents don't get pages of legal text.
MAX_PASSAGE_CHARS = 900
DEFAULT_MAX_RESULTS = 5
# The usual settings for BM25, the formula that scores the paragraphs. K1 limits how much
# repeating a word helps, and B stops long paragraphs from having an unfair advantage.
BM25_K1 = 1.2
BM25_B = 0.75
# A little extra for each topic the paragraph shares with the query.
TOPIC_MATCH_BONUS = 0.35
DOWNLOAD_USER_AGENT = "CLEAR AML capstone research tool/1.0"

# The laws and guidelines we search. "html" and "text" are the file names in legislations/, and
# each document has one or the other. We use consolidated_on and general_application_from to
# decide whether a document is too new for a case.
DOCUMENTS: tuple[Mapping[str, str], ...] = (
    {
        "key": "eu_2024_1624",
        "title": "Regulation (EU) 2024/1624 on the prevention of the use of the financial system for money laundering or terrorist financing",
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1624",
        # EUR-Lex can block automatic downloads, so we use the EU Publications Office copy.
        "download_url": "http://publications.europa.eu/resource/celex/32024R1624?language=eng",
        "html": "regulation_eu_2024_1624_amlr.html",
        "text": "",
        "version": "Published in the Official Journal on 2024-06-19",
        "applies_from": "Generally from 2027-07-10; Article 3(3)(n) and (o) entities from 2029-07-10",
        "consolidated_on": "2024-06-19",
        "general_application_from": "2027-07-10",
        "legal_form": "regulation",
    },
    {
        "key": "eu_2023_1113",
        "title": "Regulation (EU) 2023/1113 on information accompanying transfers of funds and certain crypto-assets",
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32023R1113",
        "html": "regulation_eu_2023_1113.html",
        "text": "",
        "version": "2023-05-31",
        "applies_from": "2024-12-30",
        "consolidated_on": "2023-06-09",
        "general_application_from": "2024-12-30",
        "legal_form": "regulation",
    },
    {
        # The same directive is here twice. This is the version for our 2022 cases.
        "key": "eu_2015_849_2021",
        "title": "Directive (EU) 2015/849, consolidated text as at 2021-06-30",
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:02015L0849-20210630",
        "download_url": "http://publications.europa.eu/resource/celex/02015L0849-20210630?language=eng",
        "html": "directive_eu_2015_849_consolidated_2021_06_30.html",
        "text": "",
        "version": "Consolidated text dated 2021-06-30",
        "applies_from": "EU framework in force on the 2022-09-08 reference-case date; check national transposition",
        "consolidated_on": "2021-06-30",
        "legal_form": "directive",
    },
    {
        # The newer version of the same directive, for later cases.
        "key": "eu_2015_849",
        "title": "Directive (EU) 2015/849 on the prevention of the use of the financial system for money laundering or terrorist financing",
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:02015L0849-20241230",
        "html": "directive_eu_2015_849_consolidated_2024_12_30.html",
        "text": "",
        "version": "Consolidated text dated 2024-12-30",
        "applies_from": "2015-06-25; repealed with effect from 2027-07-10",
        "consolidated_on": "2024-12-30",
        "legal_form": "directive",
    },
    {
        "key": "eu_2018_1673",
        "title": "Directive (EU) 2018/1673 on combating money laundering by criminal law",
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32018L1673",
        "html": "",
        "text": "directive_eu_2018_1673.txt",
        "version": "2018-10-23",
        # A directive only takes effect through each country's own laws, so there's no single date.
        "applies_from": "See national transposition measures",
        "consolidated_on": "2018-10-23",
        "legal_form": "directive",
    },
    {
        "key": "eba_gl_2021_02_2023_03",
        "title": "EBA Guidelines on ML/TF risk factors, EBA/GL/2021/02, consolidated with EBA/GL/2023/03",
        "url": "https://www.eba.europa.eu/sites/default/files/document_library/Publications/Guidelines/2023/EBA-GL-2023-03/1061654/Guidelines%20ML%20TF%20Risk%20Factors_consolidated.pdf.pdf",
        "html": "",
        "text": "eba_gl_2021_02_consolidated_amended_2023_03.txt",
        "version": "2021-02, amended and consolidated in 2023-03",
        "applies_from": "See EBA guideline status and national supervisory adoption",
        "consolidated_on": "2023-03-31",
        "legal_form": "guideline",
    },
)

# These words are in almost every paragraph, so they don't help us find the right one.
STOP_WORDS = {
    "about", "after", "against", "from", "into", "that", "their", "there", "these",
    "this", "those", "through", "under", "using", "with", "within", "without",
    "money", "laundering", "transaction", "transactions", "risk", "risks", "aml", "ml", "tf",
}
# Words that belong to the same topic. This is how a query about a "payment" can also find a
# paragraph that only talks about the "payer".
TOPIC_TERMS = {
    "reporting": {"report", "reporting", "suspicion", "suspicious", "fiu", "authority", "disclosure", "tipping", "off"},
    "customer_due_diligence": {"customer", "client", "beneficial", "owner", "identity", "verification", "diligence", "identify", "verify"},
    "monitoring": {"monitor", "monitoring", "ongoing", "scrutiny", "pattern", "unusual", "alert", "transaction"},
    "risk_assessment": {"risk", "assessment", "factors", "geography", "country", "product", "channel", "delivery"},
    "record_keeping": {"record", "records", "retention", "retain", "documentation", "documents"},
    "transfers": {"transfer", "transfers", "payer", "payee", "originator", "beneficiary", "crypto", "asset", "traceability", "payment"},
    "criminal_law": {"criminal", "crime", "proceeds", "conceal", "conversion", "acquisition", "possession"},
}

# Each of these HTML tags starts a new paragraph.
BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "br", "tr"}
# How we recognise page markers, article headings, paragraph numbers and words in the text.
PAGE_MARKER = re.compile(r"^--- PAGE (\d+) ---$")
ARTICLE_MARKER = re.compile(r"^(?:Article|Guideline)\s+([0-9]+[A-Za-z]?(?:\.[0-9]+)*)\b", re.IGNORECASE)
PARAGRAPH_MARKER = re.compile(r"^(\d{1,2}(?:\.\d+)*\.?|\([a-z0-9]+\))\s+")
TOKEN_PATTERN = re.compile(r"[a-z][a-z0-9-]{2,}")


@dataclass(frozen=True)
class RegulationPassage:
    """One paragraph we found, with everything needed to cite it."""

    evidence_id: str
    document_key: str
    title: str
    url: str
    article: str
    version: str
    applies_from: str
    text: str
    # Only useful to compare results with each other. It doesn't say whether the law applies.
    score: int
    temporal_status: str = "applicability not assessed"

    def as_evidence(self) -> dict[str, str]:
        """Turn the passage into evidence, so the agents can cite it like any other fact."""
        reference = f"{self.title}; {self.article}; version {self.version}; applies: {self.applies_from}; case-date status: {self.temporal_status}; {self.url}"
        return {
            "id": self.evidence_id,
            "source": "regulation",
            "reference": reference,
            "description": self.text,
        }


@dataclass(frozen=True)
class RegulationSearchResult:
    """The passages we found, and a note on which laws we could and couldn't search."""

    passages: tuple[RegulationPassage, ...]
    coverage_note: str
    query_topics: tuple[str, ...] = ()


class _HTMLTextExtractor(HTMLParser):
    """Take the readable text out of a saved web page, one paragraph at a time."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self.current: list[str] = []
        # Above zero while we're inside a script or style tag, whose text isn't part of the law.
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self.skip_depth += 1
        elif self.skip_depth == 0 and tag in BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self.skip_depth > 0:
            self.skip_depth -= 1
        elif self.skip_depth == 0 and tag in BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self.skip_depth == 0 and data.strip():
            self.current.append(data.strip())

    def _flush(self) -> None:
        """Save the paragraph we were collecting and start a new one."""
        value = " ".join(self.current).strip()
        if value:
            self.blocks.append(value)
        self.current.clear()


def download_official_sources(
    directory: Path = DEFAULT_LEGISLATIONS_DIR,
    *,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Download the laws we use in HTML and return where they are saved.

    Files we already have are kept, unless overwrite is set. A review never calls this: it
    only runs when someone starts it from the command line.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for document in DOCUMENTS:
        filename = document["html"]
        if not filename:
            continue
        destination = directory / filename
        if destination.is_file() and destination.stat().st_size > 0 and not overwrite:
            downloaded.append(destination)
            continue
        download_url = document.get("download_url", document["url"])
        headers = {"User-Agent": DOWNLOAD_USER_AGENT}
        # The Publications Office needs to be told which format and language we want.
        if "download_url" in document:
            headers.update({"Accept": "application/xhtml+xml", "Accept-Language": "eng"})
        request = Request(download_url, headers=headers)
        try:
            with urlopen(request, timeout=30) as response:
                content_type = response.headers.get("Content-Type", "").lower()
                body = response.read()
            preview = body[:5000].decode("utf-8", errors="replace").lower()
            if not body or ("html" not in content_type and b"<html" not in body[:1000].lower()):
                raise ValueError(f"Official source did not return HTML: {download_url}")
            # Some sites answer with an "are you a robot?" page, which we don't want to save.
            if "javascript is disabled" in preview or "not a robot" in preview:
                raise RuntimeError(f"The official source blocked the automatic download; save the official HTML manually: {document['url']}")
            destination.write_bytes(body)
            downloaded.append(destination)
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Could not download official source {document['url']}: {error}") from error
    return tuple(downloaded)


def _text_blocks(text: str) -> list[str]:
    """Split a text file into paragraphs, joining numbered items that run over several lines."""
    blocks: list[str] = []
    continuing = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continuing = False
            continue

        # A new item, article or page always starts a new paragraph, so it keeps its own citation.
        item = bool(PARAGRAPH_MARKER.match(line))
        boundary = PAGE_MARKER.match(line) or ARTICLE_MARKER.match(line)
        if continuing and not item and not boundary and line[0].islower():
            blocks[-1] += " " + line
        else:
            blocks.append(line)
            continuing = item
        # The item ends with its sentence. If we can't tell, we leave the lines separate.
        if line.endswith((".", ";", ":", "!", "?")):
            continuing = False
    return blocks


def _load_document_blocks(document: Mapping[str, str], directory: Path) -> tuple[list[str], str]:
    """Read one document as paragraphs, and say whether it came from HTML, text or is missing."""
    html_name = document["html"]
    if html_name and (directory / html_name).is_file():
        parser = _HTMLTextExtractor()
        parser.feed((directory / html_name).read_text(encoding="utf-8", errors="replace"))
        parser.close()
        # The last paragraph may still be waiting to be saved.
        parser._flush()
        return parser.blocks, "HTML"
    text_name = document["text"]
    if text_name and (directory / text_name).is_file():
        text = (directory / text_name).read_text(encoding="utf-8", errors="replace")
        return _text_blocks(text), "TXT"
    return [], "missing"


def _tokens(value: str) -> set[str]:
    """Pick out the words worth searching for."""
    return {token for token in TOKEN_PATTERN.findall(value.lower()) if token not in STOP_WORDS}


def _split_passages(blocks: list[str]) -> list[tuple[str, str, str]]:
    """Label each paragraph with the article, paragraph number and page it comes from."""
    passages: list[tuple[str, str, str]] = []
    # Whatever comes before the first article is the preamble.
    current_article = "Preamble"
    current_page = ""
    for block in blocks:
        page_match = PAGE_MARKER.match(block)
        if page_match:
            current_page = f"PDF page {page_match.group(1)}"
            continue
        article_match = ARTICLE_MARKER.match(block)
        if article_match:
            heading = article_match.group(0).rstrip(": ")
            current_article = heading
            remainder = block[article_match.end():].strip(" :.-")
            # A heading on its own isn't a rule, so there's nothing to search in it.
            if not remainder:
                continue
            block = remainder
        paragraph_match = PARAGRAPH_MARKER.match(block)
        paragraph = paragraph_match.group(1).rstrip(".") if paragraph_match else ""
        label = current_article
        if paragraph:
            label = f"{label}, paragraph {paragraph}"
        if current_page:
            label = f"{label}, {current_page}"
        passages.append((label, current_page, block))
    return passages


def _topic_matches(text: str) -> set[str]:
    """Find which of our topics a text talks about.

    Here we also count common words like "risk", which the word search ignores.
    """
    words = set(TOKEN_PATTERN.findall(text.lower()))
    return {
        topic for topic, aliases in TOPIC_TERMS.items()
        if words & aliases
    }


def _bm25_scores(
    documents: list[tuple[Mapping[str, str], str, str, str]],
    query_terms: set[str],
    query_topics: set[str],
) -> list[float]:
    """Give each paragraph a score for how well it matches the query.

    BM25 gives more points for rare words than for common ones. We add a small bonus when the
    paragraph is about the same topic. A high score means a good match, not that the law applies.
    """
    token_counts = [Counter(_tokens(text)) for _, _, _, text in documents]
    average_length = sum(sum(counts.values()) for counts in token_counts) / max(len(token_counts), 1)
    document_frequency = Counter(
        term for counts in token_counts for term in counts
    )
    total_documents = len(token_counts)
    scores: list[float] = []
    for (_, _, _, text), counts in zip(documents, token_counts):
        length = sum(counts.values())
        score = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            inverse_frequency = math.log(1 + (total_documents - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            denominator = frequency + BM25_K1 * (
                1 - BM25_B + BM25_B * length / max(average_length, 1)
            )
            score += inverse_frequency * frequency * (BM25_K1 + 1) / denominator
        passage_topics = _topic_matches(text)
        score += TOPIC_MATCH_BONUS * len(query_topics & passage_topics)
        scores.append(score)
    return scores


def _case_date_status(document: Mapping[str, str], case_date: date | None) -> str:
    """Say how the document's dates compare with the case, without deciding which law applies."""
    if case_date is None:
        return "case date not supplied"
    try:
        published = date.fromisoformat(document.get("consolidated_on", ""))
    except (ValueError, KeyError):
        return "check source version and applicability"
    if published > case_date:
        return "source version post-dates the case; reference context only"
    if document.get("legal_form") == "directive":
        return "directive version predates the case; check national transposition and law in force"
    if document.get("legal_form") == "guideline":
        return "guideline version predates the case; check supervisory adoption and scope"
    try:
        effective = date.fromisoformat(document["general_application_from"])
    except (ValueError, KeyError):
        return "check the regulation's application dates and scope"
    if effective > case_date:
        return "published by the case date, but general application begins later"
    return "published and general application date is on or before the case date; check jurisdiction and national implementation"


def _case_date_exclusion_reason(
    document: Mapping[str, str], case_date: date | None
) -> str | None:
    """Say why a document is too new for the case, or return None if we can use it."""
    if case_date is None:
        return None
    try:
        published = date.fromisoformat(document.get("consolidated_on", ""))
    except (ValueError, KeyError):
        return "source version date is unavailable"
    if published > case_date:
        return "source version post-dates the case"
    # A regulation can be published long before it applies, so we check that date too.
    if document.get("legal_form") == "regulation":
        try:
            effective = date.fromisoformat(document["general_application_from"])
        except (ValueError, KeyError):
            return "general application date is unavailable"
        if effective > case_date:
            return "general application begins after the case date"
    return None


def retrieve_regulations(
    query: str,
    *,
    directory: Path = DEFAULT_LEGISLATIONS_DIR,
    max_results: int = DEFAULT_MAX_RESULTS,
    case_date: date | None = None,
) -> RegulationSearchResult:
    """Find the paragraphs of our saved laws that best match the query.

    With a case_date, laws that were too new for the case are left out. The coverage note says
    which laws we searched, which are missing and which we left out.
    """
    directory = Path(directory)
    if max_results < 1:
        raise ValueError("max_results must be at least 1.")
    query_terms = _tokens(query)
    query_topics = _topic_matches(query)
    candidates: list[tuple[Mapping[str, str], str, str, str]] = []
    eligible: list[str] = []
    available: list[str] = []
    missing: list[str] = []
    excluded_by_date: list[str] = []
    for document in DOCUMENTS:
        exclusion_reason = _case_date_exclusion_reason(document, case_date)
        if exclusion_reason:
            excluded_by_date.append(f"{document['key']} ({exclusion_reason})")
            continue
        eligible.append(document["key"])
        blocks, source_format = _load_document_blocks(document, directory)
        if not blocks:
            missing.append(document["key"])
            continue
        available.append(f"{document['key']} ({source_format})")
        for article, page, text in _split_passages(blocks):
            passage_terms = _tokens(text)
            if query_terms & passage_terms or query_topics & _topic_matches(text):
                candidates.append((document, article, page, text))
    scores = _bm25_scores(candidates, query_terms, query_topics)
    ranked = sorted(
        ((score, *candidate) for score, candidate in zip(scores, candidates) if score > 0),
        key=lambda row: (-row[0], row[1]["key"], row[2], row[3], row[4]),
    )
    selected: list[RegulationPassage] = []
    per_document: dict[str, int] = {}
    # We go from the best match down, taking at most two paragraphs from each document.
    # Otherwise one long law could fill every place.
    for score, document, article, page, text in ranked:
        if len(selected) >= max_results:
            break
        if per_document.get(document["key"], 0) >= 2:
            continue
        excerpt = text[:MAX_PASSAGE_CHARS].strip()
        if len(text) > MAX_PASSAGE_CHARS:
            excerpt = excerpt.rstrip() + " …"
        # The ID is made from the passage itself, so the same passage always gets the same ID.
        identity = f"{document['key']}|{article}|{excerpt}"
        evidence_id = "reg-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        selected.append(
            RegulationPassage(
                evidence_id=evidence_id,
                document_key=document["key"],
                title=document["title"],
                url=document["url"],
                article=article,
                version=document["version"],
                applies_from=document["applies_from"],
                text=excerpt,
                score=round(score * 100),
                temporal_status=_case_date_status(document, case_date),
            )
        )
        per_document[document["key"]] = per_document.get(document["key"], 0) + 1
    if available:
        note = f"Searchable legal sources: {', '.join(available)}."
    elif eligible:
        note = (
            f"No eligible legal source text is available locally for case date "
            f"{case_date.isoformat() if case_date else 'not supplied'}; "
            "run the explicit official-source download command."
        )
    elif case_date is not None:
        note = f"No registered legal sources are eligible for case date {case_date.isoformat()}."
    else:
        note = "No legal source text is available locally; run the explicit official-source download command."
    # We say what's missing, so nobody thinks we searched everything.
    if missing:
        note += f" Not locally available: {', '.join(missing)}."
    if excluded_by_date:
        note += f" Excluded by case date: {', '.join(excluded_by_date)}."
    if not selected:
        note += " No eligible passages matched the query terms."
    return RegulationSearchResult(
        passages=tuple(selected),
        coverage_note=note,
        query_topics=tuple(sorted(query_topics)),
    )


def main() -> None:
    """Download the laws from the command line, but only if --download is given."""
    parser = argparse.ArgumentParser(description="Download CLEAR's registered official legal source pages.")
    parser.add_argument("--download", action="store_true", help="Download official EUR-Lex HTML pages into clear/legislations.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing downloaded HTML pages.")
    args = parser.parse_args()
    if not args.download:
        parser.print_help()
        return
    for path in download_official_sources(overwrite=args.overwrite):
        print(path)


if __name__ == "__main__":
    main()
