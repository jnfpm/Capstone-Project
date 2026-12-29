"""Search the local corpus of official AML laws and supervisory guidance.

This is a transparent lexical retriever, not a legal reasoning system. It ranks
source paragraphs using BM25-style term weighting plus AML topic aliases, keeps
source metadata attached, and excludes sources published or generally applicable
after a supplied case date.

With REGULATION_SEARCH=hybrid, questions are also compared with the same passages by
meaning (semantic_search.py) and the two rankings are joined.
"""

from __future__ import annotations  # Allow modern annotations without runtime evaluation.

import argparse
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from html.parser import HTMLParser
from itertools import groupby
from pathlib import Path
from typing import Mapping
from urllib.error import URLError
from urllib.request import Request, urlopen

from agents import config, semantic_search

DEFAULT_LEGISLATIONS_DIR = Path(__file__).resolve().parent / "legislations"  # Use the local source corpus.
MAX_PASSAGE_CHARS = 900  # Keep a single cited excerpt short enough for case context.
# How the keyword and the semantic ranking are joined (see _join_rankings).
RANK_OFFSET = 10  # Smaller values give the first places of each ranking more weight.
RANKING_DEPTH = 100
# Passages less similar than this are noise. It is not a test of whether a question is about AML:
# an unrelated question can reach 0.37.
MIN_SIMILARITY = 0.25
_Candidate = tuple[Mapping[str, str], str, str, str]  # Source, citation, text, text to search.
DEFAULT_MAX_RESULTS = 10  # The right passage is often between place 6 and 10.
BM25_K1 = 1.2
BM25_B = 0.75
TOPIC_MATCH_BONUS = 0.35
DOWNLOAD_USER_AGENT = "CLEAR AML capstone research tool/1.0"  # Identify this research download client.
DOCUMENTS = (  # Register official documents and the local text fallback for each source.
    {  # Describe the EU-wide Anti-Money Laundering Regulation.
        "key": "eu_2024_1624",  # Use a stable internal document key.
        "title": "Regulation (EU) 2024/1624 on the prevention of the use of the financial system for money laundering or terrorist financing",  # Preserve the official title.
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1624",  # Cite the official EUR-Lex HTML.
        "download_url": "http://publications.europa.eu/resource/celex/32024R1624?language=eng",  # Use the Publications Office CELLAR copy when EUR-Lex blocks automated downloads.
        "html": "regulation_eu_2024_1624_amlr.html",  # Store the official HTML under a clear AMLR filename.
        "text": "",  # Use the official HTML as the trusted source.
        "version": "Published in the Official Journal on 2024-06-19",  # Record the publication date.
        "applies_from": "Generally from 2027-07-10; Article 3(3)(n) and (o) entities from 2029-07-10",
        "consolidated_on": "2024-06-19",
        "general_application_from": "2027-07-10",
        "legal_form": "regulation",
    },  # Finish the AMLR source entry.
    {  # Describe the EU funds and crypto-assets transfer regulation.
        "key": "eu_2023_1113",  # Use a stable internal document key.
        "title": "Regulation (EU) 2023/1113 on information accompanying transfers of funds and certain crypto-assets",  # Preserve the official title.
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32023R1113",  # Cite the official EUR-Lex HTML.
        "html": "regulation_eu_2023_1113.html",  # Store the downloaded HTML under a predictable name.
        "text": "",  # This source has no trusted text fallback in the repository.
        "version": "2023-05-31",  # Record the act's adoption date.
        "applies_from": "2024-12-30",  # Record the general application date.
        "consolidated_on": "2023-06-09",
        "general_application_from": "2024-12-30",
        "legal_form": "regulation",
    },  # Finish the 2023 transfer regulation entry.
    {  # Describe the legacy EU AML directive provided by the user.
        "key": "eu_2015_849_2021",  # Identify the consolidation applicable to the synthetic case date.
        "replaced_by": "eu_2015_849",  # Not searched once the later consolidation applies.
        "title": "Directive (EU) 2015/849, consolidated text as at 2021-06-30",  # Preserve the historical version label.
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:02015L0849-20210630",  # Cite the official EUR-Lex historical consolidation.
        "download_url": "http://publications.europa.eu/resource/celex/02015L0849-20210630?language=eng",  # Use the official CELLAR XHTML manifestation for reliable retrieval.
        "html": "directive_eu_2015_849_consolidated_2021_06_30.html",  # Store the historical text separately from the 2024 consolidation.
        "text": "",  # Use the official historical XHTML as the trusted source.
        "version": "Consolidated text dated 2021-06-30",  # Record the historical source version.
        "applies_from": "EU framework in force on the 2022-09-08 reference-case date; check national transposition",  # State scope without treating the directive as a criminal judgment.
        "consolidated_on": "2021-06-30",
        "legal_form": "directive",
    },  # Finish the historical directive source entry.
    {  # Describe the later consolidated version retained for current reference.
        "key": "eu_2015_849",  # Use a stable internal document key.
        "title": "Directive (EU) 2015/849 on the prevention of the use of the financial system for money laundering or terrorist financing",  # Preserve the official title.
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:02015L0849-20241230",  # Cite the official consolidated EUR-Lex text.
        "html": "directive_eu_2015_849_consolidated_2024_12_30.html",  # Store the downloaded consolidated HTML.
        "text": "",  # The local PDF extraction is garbled and is intentionally not used.
        "version": "Consolidated text dated 2024-12-30",  # Identify the text version used by this corpus.
        "applies_from": "2015-06-25; repealed with effect from 2027-07-10",  # Preserve its temporal scope.
        "consolidated_on": "2024-12-30",
        "legal_form": "directive",
    },  # Finish the 2015 AML directive entry.
    {  # Describe the money-laundering criminal-law directive.
        "key": "eu_2018_1673",  # Use a stable internal document key.
        "title": "Directive (EU) 2018/1673 on combating money laundering by criminal law",  # Preserve the official title.
        "url": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32018L1673",  # Cite the official EUR-Lex HTML.
        "html": "",  # Use the readable text extracted from the supplied official PDF.
        "text": "directive_eu_2018_1673.txt",  # Use the text extracted from the local official PDF if needed.
        "version": "2018-10-23",  # Record the act's adoption date.
        "applies_from": "See national transposition measures",  # Avoid implying direct application dates for a directive.
        "consolidated_on": "2018-10-23",
        "legal_form": "directive",
    },  # Finish the 2018 criminal-law directive entry.
    {  # Describe the amended EBA risk-factor guidelines.
        "key": "eba_gl_2021_02_2023_03",  # Use a stable internal document key.
        "title": "EBA Guidelines on ML/TF risk factors, EBA/GL/2021/02, consolidated with EBA/GL/2023/03",  # Preserve the consolidated title.
        "url": "https://www.eba.europa.eu/sites/default/files/document_library/Publications/Guidelines/2023/EBA-GL-2023-03/1061654/Guidelines%20ML%20TF%20Risk%20Factors_consolidated.pdf.pdf",  # Cite the official EBA publication.
        "html": "",  # No EBA HTML version was supplied for this corpus.
        "text": "eba_gl_2021_02_consolidated_amended_2023_03.txt",  # Use the readable text extracted from the local EBA PDF.
        "version": "2021-02, amended and consolidated in 2023-03",  # Record the applicable guideline version.
        "applies_from": "See EBA guideline status and national supervisory adoption",  # Avoid claiming uniform direct effect.
        "consolidated_on": "2023-03-31",
        "legal_form": "guideline",
    },  # Finish the EBA guideline entry.
)  # Finish the source registry.
STOP_WORDS = {  # Ignore words too common to distinguish legal topics.
    "about", "after", "against", "from", "into", "that", "their", "there", "these",  # Common function words.
    "this", "those", "through", "under", "using", "with", "within", "without",  # More function words.
    "money", "laundering", "transaction", "transactions", "risk", "risks", "aml", "ml", "tf",  # Broad AML terms.
}  # Finish the search stop-word list.
TOPIC_TERMS = {
    "reporting": {"report", "reporting", "suspicion", "suspicious", "fiu", "authority", "disclosure", "tipping", "off"},
    "customer_due_diligence": {"customer", "client", "beneficial", "owner", "identity", "verification", "diligence", "identify", "verify"},
    "monitoring": {"monitor", "monitoring", "ongoing", "scrutiny", "pattern", "unusual", "alert", "transaction"},
    "risk_assessment": {"risk", "assessment", "factors", "geography", "country", "product", "channel", "delivery"},
    "record_keeping": {"record", "records", "retention", "retain", "documentation", "documents"},
    "transfers": {"transfer", "transfers", "payer", "payee", "originator", "beneficiary", "crypto", "asset", "traceability", "payment"},
    "criminal_law": {"criminal", "crime", "proceeds", "conceal", "conversion", "acquisition", "possession"},
}
BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "br", "tr"}  # Preserve paragraph boundaries from HTML.
PAGE_MARKER = re.compile(r"^--- PAGE (\d+) ---$")  # Read page markers from local text fallback files.
ARTICLE_MARKER = re.compile(r"^(?:Article|Guideline)\s+([0-9]+[A-Za-z]?(?:\.[0-9]+)*)\b", re.IGNORECASE)  # Find legal article or guideline headings.
PARAGRAPH_MARKER = re.compile(r"^(\d{1,2}(?:\.\d+)*[a-z]?\.?|\([a-z0-9]+\))\s+")  # Find paragraph labels where visible.
# What a passage is cited as. A line that only mentions an article, such as "Article 40
# (record-keeping); and", must not match: the passages after it would get the wrong citation.
ARTICLE_HEADING = re.compile(r"^‘?Article\s+(\d+)([a-z]?)$")
GUIDELINE_HEADING = re.compile(r"^Guideline\s+(\d+)(?::|\s+(?=[A-Z]))")
DIVISION_HEADING = re.compile(
    r"^(?:(?:CHAPTER|(?:SUB)?SECTION|TITLE|ANNEX)\s+[IVXL\d]+[a-z]?|ANNEX)(?=:|$)", re.IGNORECASE
)
# A line of PDF text can start in the middle of a reference: "(f) of Directive (EU) 2015/2366".
WRAPPED_REFERENCE = re.compile(r"^\([a-z0-9]+\) (?:(?:and|or|to) (?:\(|Article)|of (?:Directive|Regulation|Article)|to:$)")
LONE_MARKER = re.compile(r"^(?:\d+[a-z]?\.|\([a-z0-9]+\))$")  # HTML can put "(a)" and its text in two blocks.
EDITOR_MARKS = re.compile(r"[▼►][A-Z]\d*\s?|\s?◄")  # "▼M1", "►M5 ... ◄" show which law changed a text.
ROMAN = [
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv", "xvi",
    "xvii", "xviii", "xix", "xx", "xxi",
]
# Lines a PDF repeats on every page: "EN", "L 284/27", "12.11.2018", the page number.
PAGE_FURNITURE = re.compile(
    r"^(?:EN|L \d+/\d+|\d{1,2}\.\d{1,2}\.\d{4}|\d{1,3}|Official Journal of the European Union)$"
)
NOT_A_PROVISION = re.compile(r"^(?:Preamble|Footnote|Closing lines|CHAPTER|TITLE|(?:SUB)?SECTION)", re.IGNORECASE)
FOOTNOTE = re.compile(r"^\(\s+(\*?\d+)\s+\)")  # "( 12 ) Directive ..."; a list item is "(12)".
TOKEN_PATTERN = re.compile(r"[a-z][a-z0-9-]{2,}")  # Extract useful English search terms.
WORD_ENDINGS = (  # Longest first.
    "ations", "ation", "ional", "ions", "ings", "ion", "ing", "ies", "ied", "ity", "ious", "ous", "ed", "es", "al", "s", "e", "y",
)


@dataclass(frozen=True)  # Keep each returned excerpt and its provenance immutable.
class RegulationPassage:  # Represent one source passage suitable for case evidence.
    evidence_id: str  # Stable identifier the agents can cite.
    document_key: str  # Internal key for the source document.
    title: str  # Official document title.
    url: str  # Official source URL.
    article: str  # Article, guideline, paragraph, or page reference when available.
    version: str  # Source version or adoption date.
    applies_from: str  # Temporal applicability note from the source registry.
    text: str  # Exact retrieved passage text, shortened only at the configured limit.
    score: int  # Keyword score, 0 if only semantic search found it; not a confidence or applicability score.
    temporal_status: str = "applicability not assessed"  # Explain how the source relates to the case date.
    # In a hybrid search, its place in each ranking: "keyword 1, semantic 3". It depends on the
    # query, so it is not part of the evidence.
    matched_by: str = ""

    def as_evidence(self) -> dict[str, str]:  # Convert this passage to the agent evidence format.
        reference = f"{self.title}; {self.article}; version {self.version}; applies: {self.applies_from}; case-date status: {self.temporal_status}; {self.url}"  # Preserve provenance and temporal scope.
        return {  # Return a mapping accepted by the case-context builder.
            "id": self.evidence_id,  # Give the passage its stable evidence ID.
            "source": "regulation",  # Mark the source as a regulation or formal guideline.
            "reference": reference,  # Include title, section, version, date, and URL.
            "description": self.text,  # Include the retrieved source text verbatim.
        }  # Finish the agent-facing evidence mapping.


@dataclass(frozen=True)  # Keep the search output and its limitations together.
class RegulationSearchResult:  # Report selected passages and source coverage.
    passages: tuple[RegulationPassage, ...]  # Hold the ranked source passages.
    coverage_note: str  # Explain which local documents were available or missing.
    query_topics: tuple[str, ...] = ()  # Show which AML concepts informed the search.


class _HTMLTextExtractor(HTMLParser):  # Convert official HTML documents into paragraph text.
    def __init__(self) -> None:  # Initialize the parser's text buffers.
        super().__init__(convert_charrefs=True)  # Decode HTML entities such as non-breaking spaces.
        self.blocks: list[str] = []  # Store completed paragraph-like blocks.
        self.current: list[str] = []  # Store text for the block currently being parsed.
        self.skip_depth = 0  # Track script and style content that should not be indexed.

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # Handle opening HTML tags.
        if tag in {"script", "style", "noscript"}:  # Ignore executable and presentation content.
            self.skip_depth += 1  # Enter a region whose text is not legal source text.
        elif self.skip_depth == 0 and tag in BLOCK_TAGS:  # Keep source paragraphs separated.
            self._flush()  # Finish any text collected before this block.
        elif self.skip_depth == 0 and "no-parag" in (dict(attrs).get("class") or "").split():
            self._flush()  # Consolidated texts mark paragraph numbers with this class, not a new block.

    def handle_endtag(self, tag: str) -> None:  # Handle closing HTML tags.
        if tag in {"script", "style", "noscript"} and self.skip_depth > 0:  # Leave ignored regions safely.
            self.skip_depth -= 1  # Resume reading visible document text.
        elif self.skip_depth == 0 and tag in BLOCK_TAGS:  # Finish a visible text block.
            self._flush()  # Preserve each HTML paragraph as a searchable passage.

    def handle_data(self, data: str) -> None:  # Collect visible text nodes.
        if self.skip_depth == 0 and data.strip():  # Ignore blank nodes and skipped script/style data.
            self.current.append(data.strip())  # Keep the visible source wording.

    def _flush(self) -> None:  # Store the current block when a boundary is reached.
        value = " ".join(self.current).strip()  # Join adjacent inline elements in reading order.
        if value:  # Ignore empty formatting blocks.
            self.blocks.append(value)  # Add the completed source block.
        self.current.clear()  # Prepare the buffer for the next block.


def download_official_sources(  # Download official EUR-Lex HTML files into the local corpus.
    directory: Path = DEFAULT_LEGISLATIONS_DIR,  # Select the destination folder.
    *,  # Require the overwrite preference to be explicit.
    overwrite: bool = False,  # Preserve existing downloaded source files by default.
) -> tuple[Path, ...]:  # Return the files successfully saved.
    directory = Path(directory)  # Normalize the destination path.
    directory.mkdir(parents=True, exist_ok=True)  # Create the corpus folder when needed.
    downloaded: list[Path] = []  # Track saved official pages.
    for document in DOCUMENTS:  # Process each registered source in a predictable order.
        filename = document["html"]  # Read the local HTML filename.
        if not filename:  # Skip entries for which no HTML source is registered.
            continue  # Leave those entries to their supplied text fallback.
        destination = directory / filename  # Build the local destination path.
        if destination.is_file() and destination.stat().st_size > 0 and not overwrite:  # Reuse only a non-empty saved source by default.
            downloaded.append(destination)  # Report the existing source as available.
            continue  # Move to the next registered source.
        download_url = document.get("download_url", document["url"])  # Select the registered official retrieval endpoint.
        headers = {"User-Agent": DOWNLOAD_USER_AGENT}  # Identify the source download client.
        if "download_url" in document:  # Apply CELLAR's required format and language negotiation for this entry.
            headers.update({"Accept": "application/xhtml+xml", "Accept-Language": "eng"})  # Request the official English XHTML manifestation.
        request = Request(download_url, headers=headers)  # Build a request to the registered official endpoint.
        try:  # Fetch only the official URLs listed in the source registry.
            with urlopen(request, timeout=30) as response:  # Open the official page with a bounded timeout.
                content_type = response.headers.get("Content-Type", "").lower()  # Check the returned format.
                body = response.read()  # Read the source page once.
            preview = body[:5000].decode("utf-8", errors="replace").lower()  # Inspect the page for access challenges.
            if not body or ("html" not in content_type and b"<html" not in body[:1000].lower()):  # Reject empty responses and unexpected formats.
                raise ValueError(f"Official source did not return HTML: {download_url}")  # Do not cache empty responses or error pages.
            if "javascript is disabled" in preview or "not a robot" in preview:  # Reject anti-bot challenge pages.
                raise RuntimeError(f"The official source blocked the automatic download; save the official HTML manually: {document['url']}")  # Explain the manual fallback.
            destination.write_bytes(body)  # Save the official HTML for offline retrieval.
            downloaded.append(destination)  # Record the saved page.
        except (URLError, TimeoutError) as error:  # Report network errors without returning false success.
            raise RuntimeError(f"Could not download official source {document['url']}: {error}") from error  # Explain how to diagnose the failure.
    return tuple(downloaded)  # Return all saved or already-existing HTML paths.


def _text_blocks(text: str) -> list[str]:
    """Keep wrapped lines of a numbered or lettered TXT provision together."""
    blocks: list[str] = []
    continuing = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continuing = False
            continue

        # A new item, article or page must keep its own citation.
        item = bool(PARAGRAPH_MARKER.match(line))
        boundary = PAGE_MARKER.match(line) or ARTICLE_MARKER.match(line)
        if continuing and not item and not boundary and line[0].islower():
            blocks[-1] += " " + line
        else:
            blocks.append(line)
            continuing = item
        # Stop at the end of a sentence or list item. Leave ambiguous breaks alone.
        if line.endswith((".", ";", ":", "!", "?")):
            continuing = False
    return blocks


def _load_document_blocks(document: Mapping[str, str], directory: Path) -> tuple[list[str], str]:  # Read local HTML or text for one source.
    html_name = document["html"]  # Get the preferred HTML filename.
    if html_name and (directory / html_name).is_file():  # Prefer the official HTML page when present.
        parser = _HTMLTextExtractor()  # Create an HTML parser for this document.
        parser.feed((directory / html_name).read_text(encoding="utf-8", errors="replace"))  # Parse the saved official page.
        parser.close()  # Flush any final text collected by the parser.
        parser._flush()  # Preserve text after the final block boundary.
        return parser.blocks, "HTML"  # Return source blocks and the source format.
    text_name = document["text"]  # Get the trusted local text fallback filename.
    if text_name and (directory / text_name).is_file():  # Use the fallback only when it exists.
        text = (directory / text_name).read_text(encoding="utf-8", errors="replace")  # Read the extracted source text.
        text = re.sub(r"(?<=[a-z])ä[ \t]*(?=\n)", "\u00ad", text)  # A line-end hyphen that the PDF export misread.
        return _text_blocks(text), "TXT"
    return [], "missing"  # Report that this source is not locally searchable.


def _tokens(value: str) -> set[str]:
    """Search terms of a text, without common words and word endings."""
    return {_stem(token) for token in TOKEN_PATTERN.findall(value.lower()) if token not in STOP_WORDS}


def _stem(word: str) -> str:
    """Cut a common ending, so that "suspicious" finds "suspicion" and "prohibited" "prohibition"."""
    for ending in WORD_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


@dataclass(frozen=True)
class _Block:
    """One block of a source text and where it stands in the law."""

    section: str  # "Article 18", "ANNEX III", "Guideline 4", "Preamble", "Footnote 7"...
    paragraph: str  # "1", "3a", "4.12", or "" when the paragraph has no number.
    points: tuple[str, ...]  # ("(b)", "(ii)") for point (b)(ii).
    page: str  # "7" for text taken from a PDF.
    text: str


def _split_blocks(blocks: list[str]) -> list[_Block]:
    """Find the article (or guideline, annex, footnote), paragraph and point of each block.

    A heading stands alone on its line and its number is higher than the last one. Anything
    else that names an article is a cross-reference and stays part of the text.
    """
    result: list[_Block] = []
    section = "Preamble"  # Where we are, until the next heading.
    inserted = ""  # An article quoted in full because this law adds it to another one.
    footnote = ""  # In text taken from a PDF, footnotes run to the end of the page.
    previous = ""  # The section of the last passage, to notice that a new one started.
    chapter = last_division = ""  # To cite a section together with its chapter.
    page = ""  # HTML sources have no page numbers.
    last_number = (0, "")  # The last heading: (18, "a") for Article 18a.
    paragraph = ""  # The numbered paragraph we are in.
    points: list[str] = []  # The point we are in: ["(b)", "(ii)"] for point (b)(ii).
    opens_list = False  # The last point ended with a colon, so the next one is inside it.
    marker = ""  # A lone "3." or "(a)", waiting for the text it introduces.
    in_annex = in_table = amending = False
    for block in blocks:
        page_match = PAGE_MARKER.match(block)
        if page_match:
            page, footnote = page_match.group(1), ""
            continue

        if not EDITOR_MARKS.sub("", block).strip():
            continue
        if LONE_MARKER.match(block):
            marker = f"{marker} {block}".strip()
            continue
        if marker and not ARTICLE_HEADING.match(block) and not DIVISION_HEADING.match(block):
            block = f"{marker} {block}"
        marker = ""

        note = FOOTNOTE.match(block)
        if note:
            footnote = f"Footnote {note.group(1)}"
        elif not page:
            footnote = ""  # In HTML each footnote is one block.

        article = ARTICLE_HEADING.match(block)
        guideline = GUIDELINE_HEADING.match(block)
        division = DIVISION_HEADING.match(block)
        if footnote:
            pass  # A footnote never starts a new section.
        elif block.casefold() == "correlation table":
            in_table = True  # Pairs of article numbers from two laws. It holds no rules.
        elif in_table:
            pass
        elif article:
            number = (int(article.group(1)), article.group(2))
            if not in_annex and number > last_number and not block.startswith("‘"):
                section, inserted, last_number = " ".join(block.split()), "", number
                amending = False
            elif not in_annex:
                inserted = f", inserting {block.removeprefix('‘')}"
            continue  # Do not index a heading as if it were a legal rule.
        elif guideline and int(guideline.group(1)) == last_number[0] + 1:
            section, last_number = guideline.group(0).rstrip(": "), (int(guideline.group(1)), "")
            block = block[guideline.end():].strip()  # The title is searchable text.
        elif division:
            section, inserted = " ".join(division.group(0).split()), ""
            in_annex = section.casefold().startswith("annex")
            if section.casefold().startswith("section") and chapter:
                section = f"{chapter}, {section}"  # Every chapter has its own "SECTION 1".
            elif section.casefold().startswith("subsection") and last_division:
                section = f"{last_division}, {section}"
            elif section.casefold().startswith("chapter"):
                chapter = section
            if "subsection" not in section.casefold():
                last_division = section
            block = block[division.end():].strip(" :")
        elif block.startswith("Done at "):
            section = "Closing lines"  # Place, date and signatures after the last article.
        if (in_table and not footnote) or not block:
            continue

        if section + inserted != previous:
            previous, paragraph, points, opens_list = section + inserted, "", [], False
        if block.endswith("is amended as follows:") and not points:
            amending = True  # The numbers that follow belong to the other law.
        if footnote or (amending and not inserted):
            result.append(_Block(footnote or section, "", (), page, block))
        else:
            own = _own_number(block)
            if "." in own and "." in paragraph and _numbers(own) <= _numbers(paragraph):
                own = ""  # A line that starts with a reference: "8.10 to 8.13." inside 8.14.
            if own.startswith("("):
                points = _point_path(points, own, opens_list)
            elif own:
                paragraph, points = own, []
            elif block.endswith(":"):
                points = []  # It introduces a list of its own.
            opens_list = bool(points) and block.endswith(":")
            here = tuple(points) if own.startswith("(") else ()
            result.append(_Block(section + inserted, paragraph, here, page, block))
        if block == ";":  # The quoted text ends here.
            inserted = ""
    return result


def _numbers(paragraph: str) -> list[int]:
    return [int(number) for number in paragraph.split(".")]


def _own_number(block: str) -> str:
    """The number a block starts with: "2" or "4.12" for a paragraph, "(a)" for a point."""
    match = PARAGRAPH_MARKER.match(block)
    if not match or WRAPPED_REFERENCE.match(block):
        return ""
    marker = match.group(1)
    if marker.startswith("("):
        is_point = re.fullmatch(r"\((?:\d+|[a-z]{1,2}|[ivx]+)\)", marker)  # Not "(low) monetary".
        return marker if is_point else ""
    # "10 Article 14(5) of the AMLD" is a footnote; a paragraph is "10.".
    return marker.rstrip(".") if "." in marker else ""


def _point_path(path: list[str], marker: str, opens_list: bool) -> list[str]:
    """Place a point in its list: after "(b)", "(c)" replaces it, and a list that opens under
    it with a colon goes one level down."""
    if opens_list:
        return [*path, marker]
    for depth in range(len(path), 0, -1):
        if marker in _next_points(path[depth - 1]):
            return [*path[: depth - 1], marker]
    # Not the next one: a point in between was deleted from the law, or a new list starts.
    for depth in range(len(path), 0, -1):
        if marker.strip("()").isdigit() == path[depth - 1].strip("()").isdigit():
            return [*path[: depth - 1], marker]
    return [marker]


def _next_points(marker: str) -> set[str]:
    """The markers that can follow this one: "(i)" can be a letter or a roman number."""
    value = marker.strip("()")
    if value.isdigit():
        return {f"({int(value) + 1})"}
    following = set()
    if value in ROMAN[:-1]:
        following.add(f"({ROMAN[ROMAN.index(value) + 1]})")
    if len(value) == 1 and value != "z":
        following.add(f"({chr(ord(value) + 1)})")
    elif value == "z":
        following.add("(aa)")
    elif value[0] == value[1:] == "a" or (len(value) == 2 and value[0] == "a"):
        following.add(f"(a{chr(ord(value[1]) + 1)})")
    return following


def _passages(blocks: list[str]) -> list[tuple[str, str, str]]:
    """Return (citation, title, text) for every provision of a law that can be cited.

    A passage is one whole numbered paragraph with its points, or an article without numbers.
    A long one is divided between points or sentences, never cut. Recitals, footnotes,
    signatures and headings are left out: they explain or introduce the rules.
    """
    passages: list[tuple[str, str, str]] = []
    title = ""
    placed = [
        block for block in _split_blocks(blocks)
        if not PAGE_FURNITURE.match(block.text) and not block.section.startswith("Footnote")
    ]
    for section, in_section in groupby(placed, key=lambda block: block.section):
        members = list(in_section)
        if NOT_A_PROVISION.match(section):
            if section != "Preamble":
                title = " ".join(block.text for block in members)  # "Prohibition of disclosure".
            continue
        first = members[0]
        if (
            len(members) > 1
            and not first.paragraph
            and _looks_like_a_title(first.text)
            and not members[1].text[0].islower()  # Then it is a sentence that a line break split.
        ):
            title = first.text
            members = members[1:]
        subtitle = ""
        for paragraph, group in groupby(members, key=lambda block: block.paragraph):
            provision = list(group)
            following = provision[-1].text
            is_subtitle = provision[-1].page and len(provision) > 1 and _looks_like_a_title(following)
            if is_subtitle:  # In PDF text, the title of the next paragraph ends this one.
                provision.pop()
            topic = f"{title} {subtitle}".strip()
            last_point = ""
            for part in _parts(provision):
                passages.append((_citation(section, paragraph, part, last_point), topic, _join(part)))
                last_point = next(("".join(b.points) for b in reversed(part) if b.points), last_point)
            subtitle = following if is_subtitle else subtitle
        title = ""

    # Long text without points: tell its parts apart.
    total = Counter(citation for citation, _, _ in passages)
    number: Counter[str] = Counter()
    for index, (citation, title, text) in enumerate(passages):
        if total[citation] > 1:
            number[citation] += 1
            citation = f"{citation} (part {number[citation]} of {total[citation]})"
            passages[index] = (citation, title, text)
    return passages


def _looks_like_a_title(text: str) -> bool:
    return len(text) < 160 and text[0].isupper() and text[-1] not in ".;:,"


def _parts(blocks: list[_Block]) -> list[list[_Block]]:
    """Divide a provision that is too long for one excerpt. Every part of a list repeats the
    words that introduce the list, so that no point is shown without its rule."""
    units: list[_Block] = []
    for block in blocks:
        if len(block.text) <= MAX_PASSAGE_CHARS:
            units.append(block)
            continue
        for sentence in _long_text_parts(block.text):
            units.append(replace(block, text=sentence))
    parts: list[list[_Block]] = [[]]
    introductions: list[_Block] = []  # What introduces the list we are in, from the outside in.
    for unit in units:
        introductions = [
            block for block in introductions
            if unit.points and len(block.points) < len(unit.points)
        ]
        if parts[-1] and len(_join([*parts[-1], unit])) > MAX_PASSAGE_CHARS:
            repeated = [replace(block, text=f"{block.text} […]", points=()) for block in introductions]
            while repeated and len(_join([*repeated, unit])) > MAX_PASSAGE_CHARS:
                repeated.pop(0)  # They do not all fit: keep the closest one.
            parts.append(repeated)
        parts[-1].append(unit)
        if unit.text.endswith(":"):
            introductions.append(unit)
    return [part for part in parts if part]


def _long_text_parts(text: str) -> list[str]:
    parts = [""]
    for sentence in re.split(r"(?<=[.;:])\s+", text):
        if parts[-1] and len(parts[-1]) + len(sentence) >= MAX_PASSAGE_CHARS:
            parts.append("")
        parts[-1] = f"{parts[-1]} {sentence}".strip()
    return parts


def _join(blocks: list[_Block]) -> str:
    text = " ".join(" ".join(block.text for block in blocks).split())
    text = EDITOR_MARKS.sub("", text)
    return text.replace("\u00ad ", "").replace("\u00ad", "")  # Join a word that a line break had split.


def _citation(section: str, paragraph: str, blocks: list[_Block], last_point: str) -> str:
    label = f"{section}, paragraph {paragraph}" if paragraph else section
    points = ["".join(block.points) for block in blocks if block.points]
    own = [block for block in blocks if not block.text.endswith("[…]")]
    if last_point and own and not own[0].points:
        label += f", after point {last_point}"  # A sentence that follows a list.
    if points:
        label += f", point {points[0]}" if len(points) == 1 else f", points {points[0]} to {points[-1]}"
    pages = [block.page for block in blocks if block.page]
    if pages:
        label += f", PDF page {pages[0]}" if pages[0] == pages[-1] else f", PDF pages {pages[0]}-{pages[-1]}"
    return label


def _topic_matches(text: str) -> set[str]:
    """Return AML concepts represented in text, including broad AML terms."""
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
    """Score paragraphs with BM25 term weighting and a small topic-match bonus.

    The topic bonus helps bridge common wording differences (for example,
    "payment" and "payer"), while the score remains explainable and offline.
    It does not establish that a legal rule applies to a case.
    """
    token_counts = [Counter(_tokens(text)) for _, _, _, text in documents]
    average_length = sum(sum(counts.values()) for counts in token_counts) / max(len(token_counts), 1)
    document_frequency = Counter(
        term for counts in token_counts for term in counts.keys()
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
    """Describe source timing without deciding which law governs the case."""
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


def _exclusion_reason(document: Mapping[str, str], case_date: date | None) -> str | None:
    """Why a source is not searched: out of date for the case, or replaced by a later version."""
    reason = _case_date_exclusion_reason(document, case_date)
    if reason is None and document.get("replaced_by"):
        later = next(item for item in DOCUMENTS if item["key"] == document["replaced_by"])
        if _case_date_exclusion_reason(later, case_date) is None:
            return f"replaced by the later version {later['key']}"
    return reason


def _case_date_exclusion_reason(
    document: Mapping[str, str], case_date: date | None
) -> str | None:
    if case_date is None:
        return None
    try:
        published = date.fromisoformat(document.get("consolidated_on", ""))
    except (ValueError, KeyError):
        return "source version date is unavailable"
    if published > case_date:
        return "source version post-dates the case"
    if document.get("legal_form") == "regulation":
        try:
            effective = date.fromisoformat(document["general_application_from"])
        except (ValueError, KeyError):
            return "general application date is unavailable"
        if effective > case_date:
            return "general application begins after the case date"
    return None


def _searchable(document: Mapping[str, str], blocks: list[str]) -> list[tuple[str, str, str]]:
    """Each passage's citation, its text, and the text to search: the title says what a rule is about."""
    return [
        (article, text, f"{title}. {text}" if title else text)
        for article, title, text in _passages(blocks)
    ]


def searchable_texts(directory: Path = DEFAULT_LEGISLATIONS_DIR) -> list[str]:
    """Every text a search can compare, for saving their vectors in advance."""
    return [
        searched
        for document in DOCUMENTS
        for _, _, searched in _searchable(document, _load_document_blocks(document, directory)[0])
    ]


def _rank_by_similarity(query: str, passages: list[_Candidate]) -> list[_Candidate]:
    scores = semantic_search.similarities(query, [searched for *_, searched in passages])
    similar = [row for row in zip(scores, passages, strict=True) if row[0] >= MIN_SIMILARITY]
    similar.sort(key=lambda row: (-row[0], row[1][0]["key"], *row[1][1:]))
    return [passage for _, passage in similar]


def _join_rankings(keyword: list[_Candidate], semantic: list[_Candidate]) -> list[_Candidate]:
    """Reciprocal rank fusion: a passage earns 1 / (RANK_OFFSET + place) in each ranking.

    Only places are used, because keyword scores and similarities are on different scales.
    """
    points: dict[int, float] = {}
    candidates = {id(candidate): candidate for candidate in [*keyword, *semantic]}
    for ranking in (keyword, semantic):
        for place, candidate in enumerate(ranking[:RANKING_DEPTH], start=1):
            points[id(candidate)] = points.get(id(candidate), 0.0) + 1 / (RANK_OFFSET + place)
    return sorted(
        (candidates[key] for key in points),
        key=lambda candidate: (-points[id(candidate)], candidate[0]["key"], candidate[1]),
    )


def retrieve_regulations(  # Search local legal texts and return the best matching excerpts.
    query: str,  # Provide case-related terms to search for.
    *,  # Require optional search settings to be keyword arguments.
    directory: Path = DEFAULT_LEGISLATIONS_DIR,  # Search the project's local corpus.
    max_results: int = DEFAULT_MAX_RESULTS,  # Bound the number of returned legal excerpts.
    case_date: date | None = None,  # Provide the alert date for source-scope annotations.
    max_per_document: int | None = None,  # Limit the passages from one act; None means no limit.
    mode: str | None = None,  # "keyword" or "hybrid"; by default config.REGULATION_SEARCH.
) -> RegulationSearchResult:  # Return ranked source passages and a coverage note.
    directory = Path(directory)  # Normalize the corpus path.
    if max_results < 1:  # Require a positive result limit.
        raise ValueError("max_results must be at least 1.")  # Explain the invalid search setting.
    mode = mode or config.REGULATION_SEARCH
    if mode not in ("keyword", "hybrid"):
        raise ValueError(f"mode must be 'keyword' or 'hybrid', not {mode!r}.")
    query_terms = _tokens(query)  # Prepare query terms once for the corpus search.
    query_topics = _topic_matches(query)  # Identify legal concepts before broad terms are removed.
    passages: list[_Candidate] = []  # Everything that may be searched for this case date.
    eligible: list[str] = []  # Track sources that pass the temporal boundary.
    available: list[str] = []  # Track source documents searchable in this run.
    missing: list[str] = []  # Track source documents not yet available locally.
    excluded_by_date: list[str] = []  # Track sources outside the case-date boundary.
    for document in DOCUMENTS:  # Search every source registered for the project.
        exclusion_reason = _exclusion_reason(document, case_date)
        if exclusion_reason:
            excluded_by_date.append(f"{document['key']} ({exclusion_reason})")
            continue
        eligible.append(document["key"])
        blocks, source_format = _load_document_blocks(document, directory)  # Read the best available local form.
        if not blocks:  # Keep missing sources visible in the coverage report.
            missing.append(document["key"])  # Record this document as unavailable.
            continue  # Continue searching the available documents.
        available.append(f"{document['key']} ({source_format})")  # Record the searchable source and format.
        passages.extend((document, *passage) for passage in _searchable(document, blocks))
    candidates = [
        passage
        for passage in passages
        if query_terms & _tokens(passage[3]) or query_topics & _topic_matches(passage[3])
    ]
    keyword_scores = {
        id(candidate): score
        for score, candidate in zip(_bm25_scores(candidates, query_terms, query_topics), candidates)
        if score > 0
    }
    ranked = sorted(
        (candidate for candidate in candidates if id(candidate) in keyword_scores),
        key=lambda row: (-keyword_scores[id(row)], row[0]["key"], *row[1:]),
    )  # Prefer useful paragraphs and keep tie-breaking deterministic.
    places: dict[str, dict[int, int]] = {}
    fallback_reason = ""
    if mode == "hybrid":
        try:
            similar = _rank_by_similarity(query, passages)
        except semantic_search.SemanticSearchUnavailable as error:
            fallback_reason = str(error)
        else:
            for name, ranking in (("keyword", ranked), ("semantic", similar)):
                places[name] = {id(row): place for place, row in enumerate(ranking, start=1)}
            ranked = _join_rankings(ranked, similar)
    selected: list[RegulationPassage] = []  # Store final evidence passages.
    per_document: dict[str, int] = {}  # Count passages by source for max_per_document.
    for candidate in ranked:  # Visit candidates from best to worst.
        document, article, excerpt, _ = candidate
        if len(selected) >= max_results:  # Enforce the global result limit.
            break  # Stop once enough evidence passages have been selected.
        if max_per_document and per_document.get(document["key"], 0) >= max_per_document:
            continue  # Allow other relevant documents a chance to appear.
        identity = f"{document['key']}|{article}|{excerpt}"  # Build the stable evidence identity input.
        evidence_id = "reg-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]  # Create a stable evidence ID.
        selected.append(  # Add the selected legal excerpt with complete provenance.
            RegulationPassage(  # Construct a typed, source-backed passage.
                evidence_id=evidence_id,  # Set the stable citation ID.
                document_key=document["key"],  # Identify the source in the registry.
                title=document["title"],  # Preserve the official title.
                url=document["url"],  # Preserve the official source URL.
                article=article,  # Include the article or guideline citation.
                version=document["version"],  # Include the source version.
                applies_from=document["applies_from"],  # Include the temporal applicability note.
                text=excerpt,  # Include the exact source excerpt used by the agents.
                score=round(keyword_scores.get(id(candidate), 0) * 100),  # Preserve an easy-to-read relative relevance score.
                temporal_status=_case_date_status(document, case_date),  # Keep legal timing visible to the reviewers.
                matched_by=", ".join(
                    f"{name} {place[id(candidate)]}"
                    for name, place in places.items()
                    if id(candidate) in place
                ),
            )  # Finish the passage record.
        )  # Add the passage to the result list.
        per_document[document["key"]] = per_document.get(document["key"], 0) + 1  # Count excerpts by source.
    if available:  # Summarize exactly which sources were searchable.
        note = f"Searchable legal sources: {', '.join(available)}."  # Report available local sources.
    elif eligible:  # Explain that eligible sources are missing locally.
        note = (
            f"No eligible legal source text is available locally for case date "
            f"{case_date.isoformat() if case_date else 'not supplied'}; "
            "run the explicit official-source download command."
        )
    elif case_date is not None:  # Explain that every registered source is outside the date boundary.
        note = f"No registered legal sources are eligible for case date {case_date.isoformat()}."
    else:  # Explain what must happen before any regulation search can succeed.
        note = "No legal source text is available locally; run the explicit official-source download command."  # Report the missing corpus.
    if missing:  # Add the missing source keys to the coverage note.
        note += f" Not locally available: {', '.join(missing)}."  # Prevent a partial corpus from looking complete.
    if excluded_by_date:
        note += f" Not searched: {', '.join(excluded_by_date)}."
    if fallback_reason:
        note += f" Semantic search could not run ({fallback_reason}); only keyword search was used."
    if not selected:  # Distinguish no lexical match from missing source files.
        note += " No eligible passages matched the query terms."  # Report the empty search result accurately.
    return RegulationSearchResult(
        passages=tuple(selected),
        coverage_note=note,
        query_topics=tuple(sorted(query_topics)),
    )  # Return excerpts, topic coverage and source availability.


def main() -> None:  # Run the source-download command-line entry point.
    parser = argparse.ArgumentParser(description="Download CLEAR's registered official legal source pages.")  # Explain the command purpose.
    parser.add_argument("--download", action="store_true", help="Download official EUR-Lex HTML pages into agents/legislations.")  # Require explicit download intent.
    parser.add_argument("--overwrite", action="store_true", help="Replace existing downloaded HTML pages.")  # Make replacement explicit.
    args = parser.parse_args()  # Read the user's command-line options.
    if not args.download:  # Avoid network calls from a help or accidental invocation.
        parser.print_help()  # Show the safe usage instructions.
        return  # Exit without contacting external sources.
    for path in download_official_sources(overwrite=args.overwrite):  # Fetch only registered official pages.
        print(path)  # Report each source saved or already present.


if __name__ == "__main__":  # Allow this module to be run as a command.
    main()  # Execute the explicit downloader interface.
