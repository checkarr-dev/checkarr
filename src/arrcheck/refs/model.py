"""Data model for reference verification."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field

from arrcheck.schemas import BBox, StrictModel


class RefStatus(StrEnum):
    MATCH = "MATCH"
    PARTIAL_MINOR = "PARTIAL_MINOR"
    PARTIAL_MAJOR = "PARTIAL_MAJOR"
    NOT_FOUND = "NOT_FOUND"
    UNVERIFIABLE = "UNVERIFIABLE"
    # Nothing found, and the entry cites a web page, model or software, which
    # scholarly databases do not list: the reader checks the link instead.
    NOT_A_PAPER = "NOT_A_PAPER"


# What opening a web-page reference's link showed (see `arrcheck.refs.links`).
LinkVerdict = Literal["dead", "unrelated", "mentions_title", "unchecked"]


class DiffStatus(StrEnum):
    match = "match"
    minor = "minor"
    major = "major"
    unchecked = "unchecked"


SEVERITY: dict[DiffStatus, int] = {
    DiffStatus.match: 0,
    DiffStatus.unchecked: 0,
    DiffStatus.minor: 1,
    DiffStatus.major: 2,
}


class TitleLevel(StrEnum):
    """How closely a cited title matches a record title; lower is closer.

    Titles are compared as normalized word tokens (markup removed, Unicode
    folded, case folded, punctuation dropped).
    """

    L0 = "L0"  # the same tokens
    L1 = "L1"  # the same letters once spaces are removed ("Pre-Training" vs "Pretraining")
    L2 = "L2"  # the same content words up to stopwords and singular/plural forms
    L3 = "L3"  # one side adds or omits a subtitle, main title or generic suffix
    L4 = "L4"  # same length, each changed word a one-letter typo of a long word
    L5 = "L5"  # anything else: a different title


class DiffKind(StrEnum):
    spelling = "spelling"
    missing_from_citation = "missing_from_citation"
    not_in_record = "not_in_record"
    order = "order"
    word_removed = "word_removed"
    word_added = "word_added"
    truncated = "truncated"


class RefLocation(StrictModel):
    page: int = Field(ge=1)
    bbox: BBox | None = None


class CitedRef(StrictModel):
    key: str
    origin: Literal["bib", "pdf"]
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    authors_truncated: bool = False
    truncated_count: int | None = None
    year: int | None = None
    venue: str = ""
    doi: str = ""
    arxiv_id: str = ""
    raw: str = ""
    location: RefLocation | None = None
    # The title with the hyphens put back that joining PDF lines dropped
    # ("weakly-supervised" for "weaklysupervised"); empty when none were.
    title_hyphenated: str = ""
    # For a bib entry paired with a PDF entry: that entry's text as printed.
    pdf_raw: str = ""
    # For a bib entry: its fields with @string macros resolved, by lower-case name.
    fields: dict[str, str] = Field(default_factory=dict)


SourceName = Literal["arxiv", "semantic_scholar", "dblp", "crossref"]


class SourceRecord(StrictModel):
    source: SourceName
    identifier: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str = ""
    arxiv_id: str = ""
    url: str = ""


class DiffItem(StrictModel):
    kind: DiffKind
    position: int | None = None  # 1-based position in the citation
    cited: str = ""
    found: str = ""


class FieldDiff(StrictModel):
    field: Literal["title", "authors", "year", "venue", "doi", "arxiv_id"]
    status: DiffStatus
    cited: str = ""
    found: str = ""
    note: str = ""
    items: list[DiffItem] = Field(default_factory=list)


class SentQuery(StrictModel):
    # "web": a link a web-page reference cites, opened to check it exists.
    source: SourceName | Literal["web"]
    kind: Literal["id", "title", "title+surname", "url"]
    query: str


class LLMOpinion(StrictModel):
    """The author's local LLM on a reference no database found."""

    # None: the LLM gave no usable answer.
    label: Literal["likely_real", "likely_harmless"] | None
    explanation: str = ""


class ReferenceResult(StrictModel):
    ref: CitedRef
    status: RefStatus
    diffs: list[FieldDiff] = Field(default_factory=list)
    versions: list[SourceRecord] = Field(default_factory=list)
    closest: SourceRecord | None = None
    title_level: TitleLevel | None = None
    sources_queried: list[SourceName] = Field(default_factory=list)
    source_errors: dict[str, str] = Field(default_factory=dict)
    sent: list[SentQuery] = Field(default_factory=list)
    note: str = ""
    # For a web-page reference with a link: what the link showed. "unchecked"
    # when it could not be checked or was not opened.
    link: LinkVerdict | None = None
    llm_opinion: LLMOpinion | None = None
