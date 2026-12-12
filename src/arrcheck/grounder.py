"""Deterministically locate quoted evidence in parsed manuscript spans."""

from __future__ import annotations

import re
import unicodedata
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from math import ceil
from pathlib import Path

import pymupdf
from rapidfuzz.distance import Levenshtein

from arrcheck.schemas import BBox, EvidenceMatch, ParsedManuscript, TextSpan

_PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    "\u00ad": None,
})
# Only join letters separated by a hyphen and whitespace, not spaced dashes.
_LINE_WRAP = re.compile(r"(?<=[^\W\d_])[-‐\u00ad]\s+(?=[^\W\d_])")
# Keep apostrophes and hyphens inside words, and punctuation used in numbers.
_WORD = re.compile(r"(?:[+-](?=[.,]?\d))?(?:[.,](?=\d))?\w+(?:(?:['-]|(?<=\d)[.,](?=\d))\w+)*")
_TOKEN = re.compile(rf"(?P<word>{_WORD.pattern})|[^\s]")
_COMPOUND_HYPHEN = re.compile(r"(?<=[^\W\d_])-(?=[^\W\d_])")
_INCIDENTAL_PUNCTUATION = frozenset(",.;:!?\"'()[]{}")
_QUANTITY_SUFFIX = frozenset("%‰‱°")
_QUANTITY_OPERATOR = frozenset("+-±<>=≤≥≠≈×÷")
_DEFAULT_MIN_SCORE = 0.92
_AMBIGUITY_MARGIN = 0.02
_SPAN_PAGE = re.compile(r"p(\d+)-b\d+")

# PyMuPDF's word tuple ends with the block, line and word indices.
_PdfWord = tuple[float, float, float, float, str, int, int, int]


def _nfkc(text: str) -> tuple[str, Sequence[int]]:
    if unicodedata.is_normalized("NFKC", text):
        return text, range(len(text))

    parts: list[str] = []
    offsets = array("I")

    def emit(part: str, start: int, end: int) -> None:
        parts.append(part)
        if part == text[start:end]:
            offsets.extend(range(start, end))
        else:
            # Expansions and compositions point to the start of the source cluster.
            offsets.extend(start for _ in part)

    start, unit = 0, ""
    for i, char in enumerate(text):
        piece = unicodedata.normalize("NFKC", char)
        combined = unit + piece
        composed = unicodedata.normalize("NFKC", combined)
        if unit and (composed != combined or unicodedata.category(piece[0]).startswith("M")):
            # Keep combining marks together so canonical reordering is preserved.
            unit = composed
        else:
            emit(unit, start, i)
            start, unit = i, piece
    emit(unit, start, len(text))
    return "".join(parts), offsets


def _normalize(text: str) -> tuple[str, array[int]]:
    text, source = _nfkc(text)
    chars: list[str] = []
    offsets = array("I")
    i = 0
    while i < len(text):
        char = text[i]
        if char in "-‐\u00ad" and (wrap := _LINE_WRAP.match(text, i)):
            i = wrap.end()
            continue
        if char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                offsets.append(source[i])
        else:
            folded = char.translate(_PUNCTUATION).casefold()
            if folded:
                chars.append(folded)
                offsets.extend(source[i] for _ in folded)
        i += 1
    if chars and chars[-1] == " ":
        chars.pop()
        offsets.pop()
    return "".join(chars), offsets


def _word_char(char: str) -> bool:
    return char.isalnum() or char == "_" or unicodedata.category(char).startswith("M")


def _cuts_word(text: str, offset: int) -> bool:
    if not 0 < offset < len(text):
        return False
    left, right = text[offset - 1], text[offset]
    # Do not let an exact match truncate a quantity at a punctuation boundary.
    before = text[offset - 2] if left == " " and offset >= 2 else left
    after = text[offset + 1] if right == " " and offset + 1 < len(text) else right
    if before.isdecimal() and (after in _QUANTITY_SUFFIX or after in _QUANTITY_OPERATOR):
        return True
    if after.isdecimal() and (before in _QUANTITY_OPERATOR or unicodedata.category(before) == "Sc"):
        return True
    if right.isdecimal() and left in ".,":
        return True
    if _word_char(left) and _word_char(right):
        return True
    for i in (offset - 1, offset):
        if not 0 < i < len(text) - 1:
            continue
        before, char, after = text[i - 1], text[i], text[i + 1]
        if char in "'-" and _word_char(before) and _word_char(after):
            return True
        if char in ".," and before.isdecimal() and after.isdecimal():
            return True
    return False


def _exact_starts(text: str, needle: str) -> Iterator[int]:
    start = text.find(needle)
    while start != -1:
        if not _cuts_word(text, start) and not _cuts_word(text, start + len(needle)):
            yield start
        start = text.find(needle, start + 1)


def _lexical_tokens(text: str) -> Iterator[re.Match[str]]:
    for token in _TOKEN.finditer(text):
        if token.lastgroup == "word" or token[0] not in _INCIDENTAL_PUNCTUATION:
            yield token


def _token_key(token: re.Match[str]) -> str:
    # The PDF parser can already have removed a physical-wrap hyphen. Only
    # reconcile joins *inside* a word; whitespace and numeric joins still matter.
    value = token[0]
    return _COMPOUND_HYPHEN.sub("", value) if "-" in value else value


def _words_in_boxes(words: list[_PdfWord], boxes: Sequence[BBox]) -> list[_PdfWord]:
    selected: list[_PdfWord] = []
    seen: set[int] = set()
    # Visit boxes in manuscript reading order, not PDF insertion order.
    for x0, y0, x1, y1 in boxes:
        for i, word in enumerate(words):
            if (
                i not in seen
                and 2 * x0 <= word[0] + word[2] <= 2 * x1
                and 2 * y0 <= word[1] + word[3] <= 2 * y1
            ):
                selected.append(word)
                seen.add(i)
    return selected


def _word_interval(text: str, needle: str, *, prefix_at_end: bool) -> tuple[int, int] | None:
    if not prefix_at_end:
        starts = _exact_starts(text, needle)
        start = next(starts, None)
        if start is not None:
            return (start, start + len(needle)) if next(starts, None) is None else None

    quote_tokens = tuple(map(_token_key, _lexical_tokens(needle)))
    tokens = list(_lexical_tokens(text))
    if not quote_tokens or not tokens:
        return None
    values = tuple(map(_token_key, tokens))
    if prefix_at_end:
        # A cross-page quote can only begin at the tail of this page's evidence.
        for size in range(min(len(values), len(quote_tokens) - 1), 0, -1):
            if values[-size:] == quote_tokens[:size]:
                return tokens[-size].start(), tokens[-1].end()
        return None

    size = len(quote_tokens)
    hit: tuple[int, int] | None = None
    for start in range(len(tokens) - size + 1):
        if values[start] == quote_tokens[0] and values[start:start + size] == quote_tokens:
            if hit is not None:
                return None
            hit = tokens[start].start(), tokens[start + size - 1].end()
    return hit


def _refined_match(
    match: EvidenceMatch, needle: str, words: list[_PdfWord], *, prefix_at_end: bool = False
) -> EvidenceMatch:
    if not needle or not words:
        return match
    starts: list[int] = []
    pos = 0
    for word in words:
        starts.append(pos)
        pos += len(word[4]) + 1
    text, offsets = _normalize(" ".join(word[4] for word in words))
    interval = _word_interval(text, needle, prefix_at_end=prefix_at_end)
    if interval is None:
        return match
    start, end = interval
    first = bisect_right(starts, offsets[start]) - 1
    last = bisect_right(starts, offsets[end - 1]) - 1
    selected = words[first:last + 1]
    bbox = (
        min(word[0] for word in selected), min(word[1] for word in selected),
        max(word[2] for word in selected), max(word[3] for word in selected),
    )
    return match.model_copy(update={"bbox": bbox})


def refine_bbox(match: EvidenceMatch, doc_or_pdf_path: pymupdf.Document | str | Path) -> EvidenceMatch:
    """Shrink a verified match's existing bbox to the words on its first page.

    Coordinates stay in PyMuPDF's unrotated page space. The existing box is
    the search region for a standalone match; pass ``pdf_path`` while
    grounding to restrict the search to each touched span's box separately.
    If the words cannot be located uniquely, keep the existing box.
    """
    if not match.verified or match.page is None or match.bbox is None:
        return match
    if not isinstance(doc_or_pdf_path, pymupdf.Document):
        with pymupdf.open(doc_or_pdf_path) as pdf:
            return refine_bbox(match, pdf)

    source = doc_or_pdf_path[match.page - 1].get_text("words")
    crosses_page = any(
        int(location[1]) != match.page
        for span_id in match.span_ids
        if (location := _SPAN_PAGE.fullmatch(span_id))
    )
    needle, _ = _normalize(match.quote)
    return _refined_match(
        match, needle, _words_in_boxes(source, [match.bbox]), prefix_at_end=crosses_page
    )


@dataclass(frozen=True)
class _Document:
    text: str
    offsets: array[int]
    span_starts: list[int]
    spans: list[TextSpan]
    pdf: pymupdf.Document | None
    _page_words: dict[int, list[_PdfWord]] = field(default_factory=dict)

    @classmethod
    def build(cls, ms: ParsedManuscript, pdf: pymupdf.Document | None = None) -> _Document:
        spans = sorted((s for s in ms.spans if s.text.strip()), key=lambda s: s.reading_order)
        starts: list[int] = []
        pos = 0
        for span in spans:
            starts.append(pos)
            pos += len(span.text) + 1  # One newline separator between spans.
        text, offsets = _normalize("\n".join(span.text for span in spans))
        return cls(text, offsets, starts, spans, pdf)

    @cached_property
    def token_boundaries(self) -> tuple[list[int], list[int]]:
        starts: list[int] = []
        ends: list[int] = []
        for token in _TOKEN.finditer(self.text):
            starts.append(token.start())
            ends.append(token.end())
        return starts, ends

    def locate(self, quote: str, start: int, end: int, score: float) -> EvidenceMatch:
        first = bisect_right(self.span_starts, self.offsets[start]) - 1
        last = bisect_right(self.span_starts, self.offsets[end - 1]) - 1
        touched = self.spans[first:last + 1]
        page = touched[0].page
        x0, y0, x1, y1 = touched[0].bbox
        for span in touched[1:]:
            if span.page == page:
                sx0, sy0, sx1, sy1 = span.bbox
                x0, y0, x1, y1 = min(x0, sx0), min(y0, sy0), max(x1, sx1), max(y1, sy1)
        match = EvidenceMatch(
            quote=quote,
            page=page,
            section_id=touched[0].section_id,
            bbox=(x0, y0, x1, y1),
            match_score=score,
            verified=True,
            span_ids=[span.span_id for span in touched],
        )
        if self.pdf is None:
            return match
        if page not in self._page_words:
            self._page_words[page] = self.pdf[page - 1].get_text("words")
        for i in range(first + 1, last + 1):
            if self.spans[i].page != page:
                end = bisect_left(self.offsets, self.span_starts[i], lo=start, hi=end)
                break
        return _refined_match(
            match,
            self.text[start:end].rstrip(),
            _words_in_boxes(self._page_words[page], [span.bbox for span in touched if span.page == page]),
        )


def _unlocated(quote: str, score: float = 0.0) -> EvidenceMatch:
    return EvidenceMatch(
        quote=quote,
        page=None,
        section_id=None,
        bbox=None,
        match_score=score,
        verified=False,
        span_ids=[],
    )


@dataclass(frozen=True, slots=True)
class _Alignment:
    start: int
    end: int
    score: float

    def same_occurrence(self, other: _Alignment, quote_length: int) -> bool:
        # Nearby windows can differ only by an insertion or deletion at an edge.
        # The sum of their edit distances bounds that boundary movement.
        edits = round((1 - self.score) * max(quote_length, self.end - self.start))
        other_edits = round((1 - other.score) * max(quote_length, other.end - other.start))
        return (
            self.start < other.end
            and other.start < self.end
            and max(abs(self.start - other.start), abs(self.end - other.end)) <= edits + other_edits
        )


def _ground_fuzzy(
    quote: str, needle: str, document: _Document, min_score: float
) -> _Alignment | EvidenceMatch:
    length = len(needle)
    slack = max(2, ceil(length * 0.15))
    starts, ends = document.token_boundaries
    words = tuple(map(_token_key, _lexical_tokens(needle)))
    candidate_floor = max(0.0, min_score - _AMBIGUITY_MARGIN)
    best_score = 0.0
    best: _Alignment | None = None
    contenders: list[_Alignment] = []
    cutoff = candidate_floor
    for start in starts:
        min_end = start + length - slack
        if min_end > len(document.text):
            break
        first = bisect_left(ends, min_end)
        last = bisect_right(ends, start + length + slack, lo=first)
        for i in range(first, last):
            end = ends[i]
            source = document.text[start:end]
            score = Levenshtein.normalized_similarity(
                needle, source, score_cutoff=min(best_score, cutoff)
            )
            best_score = max(best_score, score)
            if (
                score < cutoff or not score
                or _cuts_word(document.text, start) or _cuts_word(document.text, end)
                or tuple(map(_token_key, _lexical_tokens(source))) != words
            ):
                continue
            candidate = _Alignment(start, end, score)
            if best is None or score > best.score:
                best = candidate
                cutoff = max(candidate_floor, score - _AMBIGUITY_MARGIN)
            contenders.append(candidate)

    if best is None:
        return _unlocated(quote, best_score)
    if best.score < min_score or any(
        candidate.score >= cutoff and not best.same_occurrence(candidate, length)
        for candidate in contenders
    ):
        return _unlocated(quote, best_score)
    return best


def _align(quote: str, document: _Document, min_score: float) -> _Alignment | EvidenceMatch:
    """Where ``quote`` occurs in the normalized text, or an unlocated match."""
    needle, _ = _normalize(quote)
    if len(needle) < 20 or sum(1 for _ in _WORD.finditer(needle)) < 4:
        return _unlocated(quote)
    starts = _exact_starts(document.text, needle)
    start = next(starts, -1)
    if start < 0:
        return _ground_fuzzy(quote, needle, document, min_score)
    if next(starts, -1) >= 0:
        return _unlocated(quote, 1.0)
    return _Alignment(start, start + len(needle), 1.0)


def _ground(quote: str, document: _Document, min_score: float) -> EvidenceMatch:
    found = _align(quote, document, min_score)
    if isinstance(found, EvidenceMatch):
        return found
    return document.locate(quote, found.start, found.end, found.score)


def ground_quote(
    quote: str,
    ms: ParsedManuscript,
    *,
    min_score: float = _DEFAULT_MIN_SCORE,
    pdf_path: str | Path | None = None,
) -> EvidenceMatch:
    """Find a quote of at least 20 normalized characters and four words.

    Whole-word exact matches take priority. Fuzzy matching compares the whole
    normalized quote to token-bounded windows within 15% of its length
    (rounded up). Only extraction-equivalent differences, such as incidental
    punctuation or a missing within-word hyphen, can verify. Words, numbers
    and meaning-bearing symbols (including units such as %) must still agree.
    The score is 1 minus Levenshtein distance divided by the longer length,
    with a default threshold of 0.92. Duplicate exact hits or distinct fuzzy
    hits within 0.02 of the best eligible score have no reported location.

    For a verified match, report the page and section of the first touched
    span. Without a PDF, the bbox unions the touched spans on that page;
    with ``pdf_path``, it narrows to the matched words when available. Both
    use unrotated PDF page coordinates. ``span_ids`` includes later pages.
    """
    if pdf_path is not None:
        with pymupdf.open(pdf_path) as pdf:
            return _ground(quote, _Document.build(ms, pdf), min_score)
    return _ground(quote, _Document.build(ms), min_score)


def ground_quotes(
    quotes: Iterable[str], ms: ParsedManuscript, *, pdf_path: str | Path | None = None
) -> list[EvidenceMatch]:
    """Ground quotes in input order using one manuscript stream and PDF handle."""
    if pdf_path is not None:
        with pymupdf.open(pdf_path) as pdf:
            document = _Document.build(ms, pdf)
            return [_ground(quote, document, _DEFAULT_MIN_SCORE) for quote in quotes]
    document = _Document.build(ms)
    return [_ground(quote, document, _DEFAULT_MIN_SCORE) for quote in quotes]



@dataclass(frozen=True, slots=True)
class Passage:
    """A grounded quote and where it sits in the paper's own text.

    ``text`` is the text of the touched spans joined by newlines, as
    extracted; ``text[start:end]`` is the stretch the quote matched. Both
    offsets are 0 and ``text`` is empty when the quote did not verify.
    """

    match: EvidenceMatch
    text: str = ""
    start: int = 0
    end: int = 0


def ground_passages(
    quotes: Iterable[str], ms: ParsedManuscript, *, pdf: pymupdf.Document | None = None
) -> list[Passage]:
    """Ground quotes like ``ground_quotes``, keeping the matched text of the paper."""
    document = _Document.build(ms, pdf)
    passages: list[Passage] = []
    for quote in quotes:
        aligned = _align(quote, document, _DEFAULT_MIN_SCORE)
        if isinstance(aligned, EvidenceMatch):
            passages.append(Passage(aligned))
            continue
        match = document.locate(quote, aligned.start, aligned.end, aligned.score)
        start, end = document.offsets[aligned.start], document.offsets[aligned.end - 1] + 1
        first = bisect_right(document.span_starts, start) - 1
        last = bisect_right(document.span_starts, end - 1) - 1
        base = document.span_starts[first]
        text = "\n".join(span.text for span in document.spans[first : last + 1])
        passages.append(Passage(match, text, start - base, end - base))
    return passages
