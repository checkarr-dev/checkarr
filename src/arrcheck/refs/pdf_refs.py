"""Split the PDF reference list into cited references."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from arrcheck.grounder import ground_quotes
from arrcheck.refs.model import CitedRef, RefLocation
from arrcheck.refs.normalize import extract_arxiv_id, extract_doi
from arrcheck.schemas import BBox, ParsedManuscript, TextSpan

_INDENT_TOLERANCE = 2.0
_GROUND_CHARS = 200

_NUMBERING_RE = re.compile(r"^[\dA-Z]*(?:\.\d+)*\.?\s+(?=\S)")
_NUMERIC_START_RE = re.compile(r"^\[\d+\]")
_ANCHOR_RE = re.compile(r"\.\s+((?:19|20)\d{2})[a-z]?\.\s")
# Venue details that start in lower case: "pages 1-10", "pp. 3", "bioRxiv".
_LOWER_VENUE = r"pages?\s|pp\.\s|arXiv|bioRxiv|medRxiv"
# Capital letters of the Latin, Greek and Cyrillic scripts ("Íkala", "Łódź").
_UPPER = "[" + "".join(re.escape(chr(c)) for c in range(0x530) if chr(c).isupper()) + "]"
_TITLE_END_RE = re.compile(
    rf"\.\s+(?={_UPPER}|In\s|{_LOWER_VENUE}|http|www\.|(?:19|20)\d{{2}}\s)"
    r"|(?P<q>[?!])\s+(?=In\s|arXiv|http|www\.)"
    rf"|(?P<qu>[?!])\s+(?={_UPPER})"
)
_LATER_END_RE = re.compile(rf"\.\s+(?={_UPPER}|In\s)")
_CAPTION_RE = re.compile(r"^(?:Table|Figure|Fig\.)\s*\d+\s*[:.]")
# The whole first word: "References.", "References*", "Bibliographie" start the
# list; "Reference-based ..." and "Referencing ..." do not.
_REFERENCES_HEADING_RE = re.compile(r"(?:references?|bibliograph(?:y|ie))(?![\w-])")
_QUOTE_RE = re.compile(r"\"([^\"]+)\"|\u201c([^\u201d]+)\u201d")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_URL_RE = re.compile(r"https?:(?:\s*//)?\S*|www\.\S*")
_AUTHOR_SPLIT_RE = re.compile(r",|\s+and\s+")
_OTHERS_RE = re.compile(r"^(?:(\d+)\s+)?others\.?$")
_NAME_HYPHEN_RE = re.compile(r"(\w)-\s+(\w)")
_WORD_RE = re.compile(r"\w")
_ET_AL_RE = re.compile(r"\bet\s+al\.?", re.IGNORECASE)
_HYPHEN_END_RE = re.compile(r"[^\W\d_]-$")
# "LLM-" / "GPT-" at a line end: the hyphen is part of a compound ("LLM-based").
_ACRONYM_HYPHEN_END_RE = re.compile(r"\b[A-Z]{2,}-$")
# A URL, DOI or arXiv ID; LaTeX breaks these after "-", ".", "/", "_" or ":".
_ID_MARK_RE = re.compile(r"https?:|www\.|doi:|doi\.org|arxiv:|\b10\.\d{4,9}/", re.IGNORECASE)
_ID_BREAK_CHARS = "-./_:"
# Page and footer numbers: digits only, merged into one span ("9 20132").
_FOOTER_RE = re.compile(r"^\d+(?:\s+\d+)*$")


def _id_continues(text: str, fragment: str) -> bool:
    """Whether ``fragment`` continues a URL or identifier that ``text`` breaks off.

    The break character is kept and nothing is inserted. A final "." may also end
    a sentence, so it continues only before a lower-case letter or a digit.
    """
    token = text.rsplit(None, 1)[-1]
    if token[-1] not in _ID_BREAK_CHARS or not _ID_MARK_RE.search(token):
        return False
    return token[-1] != "." or fragment[0].islower() or fragment[0].isdigit()


def references_section(ms: ParsedManuscript) -> list[TextSpan] | None:
    """Spans of the first References/Bibliography section, heading excluded.

    The heading's first word must be the whole word, so a section such as
    "5.1 Reference-based Topic Segmentation" is not taken for the list.
    """
    for section in ms.sections:
        title = _NUMBERING_RE.sub("", section.title.strip()).casefold()
        if not _REFERENCES_HEADING_RE.match(title):
            continue
        ids = set(section.span_ids)
        spans = sorted(
            (s for s in ms.spans if s.span_id in ids), key=lambda s: s.reading_order
        )
        if spans and spans[0].text.strip() == section.title.strip():
            spans = spans[1:]
        return spans
    return None


def _left_edges(spans: list[TextSpan], middle: float) -> dict[bool, float]:
    """Minimum x0 per column side (True = right of `middle`)."""
    edges: dict[bool, float] = {}
    for span in spans:
        side = span.bbox[0] >= middle
        edges[side] = min(edges.get(side, span.bbox[0]), span.bbox[0])
    return edges


def _starts_entry(span: TextSpan, edges: dict[bool, float], middle: float) -> bool:
    if _NUMERIC_START_RE.match(span.text.lstrip()):
        return True
    edge = edges.get(span.bbox[0] >= middle, span.bbox[0])
    return span.bbox[0] <= edge + _INDENT_TOLERANCE


def _drop_captions(
    spans: list[TextSpan], edges: dict[bool, float], middle: float
) -> list[TextSpan]:
    """Drop each Table/Figure caption and the spans after it up to the next entry start."""
    kept: list[TextSpan] = []
    in_caption = False
    for span in spans:
        if _CAPTION_RE.match(span.text.lstrip()):
            in_caption = True
        elif not in_caption or _starts_entry(span, edges, middle):
            in_caption = False
            kept.append(span)
    return kept


def _modal_x1(spans: list[TextSpan]) -> float:
    return Counter(round(s.bbox[2]) for s in spans).most_common(1)[0][0]


def _infer_right_edge(
    spans: list[TextSpan], edges: dict[bool, float], middle: float
) -> None:
    """A right column holding only continuation lines has the hanging indent as
    its minimum x0. When that minimum sits at least half an indent right of where
    a column as wide as the left one would start, use that start as its edge."""
    if False not in edges or True not in edges:
        return
    left = [s for s in spans if s.bbox[0] < middle]
    right = [s for s in spans if s.bbox[0] >= middle]
    indents = [
        s.bbox[0] - edges[False]
        for s in left
        if s.bbox[0] > edges[False] + _INDENT_TOLERANCE
    ]
    if not indents:
        return
    # Left width from the modal x1 (robust to overflowing lines); right column
    # from its max x1 (short single-line entries must not pull it in, and an
    # overestimate only makes the rule fire less).
    right_x1 = max(s.bbox[2] for s in right)
    expected = right_x1 - (_modal_x1(left) - edges[False])
    if edges[True] - expected >= min(indents) / 2:
        edges[True] = expected


def _split_entries(spans: list[TextSpan]) -> list[list[TextSpan]]:
    # Column side: left or right of the midpoint of all reference spans. The
    # left edge of a side is taken across pages, so a page or column holding
    # only continuation lines does not take the indent as its own edge.
    spans = [s for s in spans if s.text.strip()]
    if not spans:
        return []
    middle = (min(s.bbox[0] for s in spans) + max(s.bbox[2] for s in spans)) / 2
    # A page or footer number centred on the page sits across the middle,
    # where no reference line in a column does.
    spans = [
        s
        for s in spans
        if not (_FOOTER_RE.match(s.text.strip()) and s.bbox[0] < middle < s.bbox[2])
    ]
    captionless = [s for s in spans if not _CAPTION_RE.match(s.text.lstrip())]
    body = _drop_captions(spans, _left_edges(captionless, middle), middle)
    if not body:
        return []
    edges = _left_edges(body, middle)
    _infer_right_edge(body, edges, middle)

    entries: list[list[TextSpan]] = []
    for span in body:
        if _starts_entry(span, edges, middle) or not entries:
            entries.append([span])
        else:
            entries[-1].append(span)
    return entries


def _join(spans: list[TextSpan]) -> tuple[str, list[int]]:
    """The entry text, and the offsets in it where a line-end hyphen was dropped."""
    text = ""
    joins: list[int] = []
    for span in spans:
        fragment = span.text.strip()
        if not fragment:
            continue
        lead = len(span.text) - len(span.text.lstrip())
        if not text:
            text = fragment
            start = 0
        elif _id_continues(text, fragment):
            start = len(text)
            text += fragment
        elif _HYPHEN_END_RE.search(text):
            keep = not fragment[0].islower() or _ACRONYM_HYPHEN_END_RE.search(text)
            if not keep:
                text = text[:-1]
                joins.append(len(text))
            start = len(text)
            text += fragment
        else:
            text += " "
            start = len(text)
            text += fragment
        joins.extend(start + j - lead for j in span.hyphen_joins if 0 < j - lead < len(fragment))
    return text, joins


def _rehyphenate(title: str, text: str, joins: list[int]) -> str:
    """``title`` with a hyphen at each join that falls inside it in ``text``."""
    start = text.find(title) if title else -1
    if start < 0:
        return ""
    cuts = sorted(j - start for j in joins if 0 < j - start < len(title))
    if not cuts:
        return ""
    parts = [title[a:b] for a, b in zip([0, *cuts], [*cuts, len(title)], strict=True)]
    return "-".join(parts)


def _authors(text: str) -> tuple[list[str], bool, int | None]:
    truncated = False
    count: int | None = None
    if _ET_AL_RE.search(text):
        truncated = True
        text = _ET_AL_RE.sub("", text)
    authors: list[str] = []
    for part in _AUTHOR_SPLIT_RE.split(text):
        name = part.strip().rstrip(".,").strip().replace(" \u02db", "\u02db")
        if not _WORD_RE.search(name):
            continue
        if name.casefold() in ("alia", "alii", "et alia", "et alii"):
            truncated = True  # "and alia": a Latin "and others"
            continue
        others = _OTHERS_RE.match(name)
        if others:
            truncated = True
            # acl_natbib prints "and others" as "and 1 others": 1 is no count.
            n = int(others.group(1) or 0)
            count = n if n >= 2 else None
            continue
        # Line-wrap hyphen: dropped before lower case, kept before a capital.
        name = _NAME_HYPHEN_RE.sub(
            lambda m: m[1] + ("" if m[2].islower() else "-") + m[2], name
        )
        authors.append(name)
    return authors, truncated, count


def _title_end(rest: str) -> re.Match[str] | None:
    """First title terminator; `? ` + capital ends the title only when no
    later `. ` + capital / `In ` terminator follows (a `?` inside the title)."""
    for end in _TITLE_END_RE.finditer(rest):
        if end.group("qu") and _LATER_END_RE.search(rest, end.end()):
            continue
        return end
    return None


def _ground_text(text: str) -> str:
    """First `_GROUND_CHARS` characters of the entry, cut back to a word boundary."""
    if len(text) <= _GROUND_CHARS:
        return text
    head = text[:_GROUND_CHARS]
    if text[_GROUND_CHARS].isspace():
        return head.rstrip()
    cut = head.rfind(" ")
    return head[:cut].rstrip() if cut > 0 else head


def _fields(text: str) -> dict[str, object]:
    anchor = _ANCHOR_RE.search(text)
    if anchor:
        authors_text = text[: anchor.start()]
        year: int | None = int(anchor.group(1))
        rest = text[anchor.end() :]
        end = _title_end(rest)
        if end:
            title = rest[: end.start() + (1 if rest[end.start()] in "?!" else 0)]
            venue = rest[end.end() :]
        else:
            title, venue = rest, ""
        title = title.strip().rstrip(".").strip()
    else:
        quote = _QUOTE_RE.search(text)
        if quote is None:
            return {"title": ""}
        title = (quote.group(1) or quote.group(2)).strip().rstrip(",.").strip()
        authors_text = _NUMERIC_START_RE.sub("", text[: quote.start()].lstrip())
        years = _YEAR_RE.findall(text)
        year = int(years[-1]) if years else None
        venue = text[quote.end() :].lstrip(" ,")
    authors, truncated, count = _authors(authors_text)
    venue = " ".join(_URL_RE.sub("", venue).split())
    return {
        "title": title,
        "year": year,
        "venue": venue,
        "authors": authors,
        "authors_truncated": truncated,
        "truncated_count": count,
    }


def _union_bbox(spans: list[TextSpan]) -> BBox:
    page = spans[0].page
    boxes = [s.bbox for s in spans if s.page == page]
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def pdf_references(
    ms: ParsedManuscript, pdf_path: Path | None = None
) -> list[CitedRef]:
    """Cited references parsed from the manuscript's reference list, in order."""
    spans = references_section(ms)
    if not spans:
        return []
    entries = _split_entries(spans)
    joined = [_join(entry) for entry in entries]
    texts = [text for text, _ in joined]
    matches = (
        ground_quotes([_ground_text(t) for t in texts], ms, pdf_path=pdf_path)
        if pdf_path is not None
        else [None] * len(texts)
    )
    refs: list[CitedRef] = []
    for n, (entry, (text, joins), match) in enumerate(
        zip(entries, joined, matches, strict=True), start=1
    ):
        if match is not None and match.verified and match.page is not None:
            location = RefLocation(page=match.page, bbox=match.bbox)
        else:
            location = RefLocation(page=entry[0].page, bbox=_union_bbox(entry))
        fields = _fields(text)
        refs.append(
            CitedRef(
                key=f"pdf:{n}",
                origin="pdf",
                raw=text,
                doi=extract_doi(text),
                arxiv_id=extract_arxiv_id(text),
                location=location,
                title_hyphenated=_rehyphenate(str(fields["title"]), text, joins),
                **fields,  # type: ignore[arg-type]
            )
        )
    return refs
