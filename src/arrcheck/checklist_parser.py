"""Parser for the ACL 2026 Responsible NLP Checklist PDF.

Checkbox encoding, as PyMuPDF reads the published pdfTeX checklists:
there are no AcroForm widgets or annotations. Every answer box is a ``□``
glyph (font MSAM10); the answer is a second glyph drawn on top of it:

* ``✓`` (Dingbats)            -> Yes
* ``✗`` (Dingbats)            -> No
* a ~5pt ``N/A`` text span    -> N/A
* nothing                     -> the authors did not respond

The item label (``A1.``, ``B6.``, section header ``D.``) is the text on the
same line immediately right of the box. Label and question are upright, the
authors' response is italic, and an empty response is the literal text
``(left blank)``. The grey legend box on page 1 repeats the same glyphs, and a
footnote below a short rule names the venue-specific checklist subset.

Answers are read from this glyph geometry only, never from nearby keywords.
Anything ambiguous becomes ``Answer.UNPARSED`` with a parse warning.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from arrcheck.schemas import Answer, BBox

BOX_CHAR = "□"
_MARK_ANSWERS = {"✓": Answer.YES, "✗": Answer.NO, "N/A": Answer.NA}
_LABEL_RE = re.compile(r"^([A-Z]\d{0,2})\.(?:\s+|$)")
_LEFT_BLANK_RE = re.compile(r"\(\s*left blank\s*\)", re.IGNORECASE)
_VERSION_RE = re.compile(
    r"([A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*)* \d{4}) used a subset of (?:the )?ARR checklist form"
)
_CHECKLIST_TITLE = "Responsible NLP Checklist"

# Spans whose baselines differ by at most this many points share a text line.
_BASELINE_TOL = 2.0
# A label starts at most this far right of its checkbox.
_MAX_LABEL_GAP = 30.0
# A footnote rule is a horizontal stroke narrower than this share of the page.
_FOOTNOTE_RULE_MAX_WIDTH = 0.4


@dataclass(frozen=True, slots=True)
class Glyph:
    """One PyMuPDF text span, reduced to what checkbox geometry needs."""

    page: int
    bbox: BBox
    text: str
    size: float
    italic: bool
    baseline: float

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return (x0 + x1) / 2, (y0 + y1) / 2


@dataclass(slots=True)
class _Line:
    page: int
    bbox: BBox
    text: str
    italic: bool
    boxes: list[Glyph] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ChecklistEntry:
    """A labelled checkbox with its question and response, before filtering."""

    label: str
    answer: Answer
    question_text: str
    response: str | None
    raw_text: str
    warnings: tuple[str, ...]


def _contains(bbox: BBox, point: tuple[float, float]) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 <= point[0] <= x1 and y0 <= point[1] <= y1


def _squash(text: str) -> str:
    return " ".join(text.split())


def _build_lines(glyphs: list[Glyph]) -> list[_Line]:
    """Group text glyphs into lines by baseline, in reading order."""
    rows: list[list[Glyph]] = []
    for g in sorted(glyphs, key=lambda g: (g.page, g.baseline, g.bbox[0])):
        row = rows[-1] if rows else None
        if row and row[0].page == g.page and g.baseline - row[0].baseline <= _BASELINE_TOL:
            row.append(g)
        else:
            rows.append([g])

    lines: list[_Line] = []
    for row in rows:
        inked = [g for g in row if g.text.strip()]
        if not inked:
            continue
        row.sort(key=lambda g: g.bbox[0])
        parts: list[str] = []
        prev: Glyph | None = None
        for g in row:
            if prev is not None and g.bbox[0] - prev.bbox[2] > 0.25 * g.size:
                parts.append(" ")
            parts.append(g.text)
            prev = g
        italic_chars = sum(len(g.text.strip()) for g in inked if g.italic)
        lines.append(
            _Line(
                page=row[0].page,
                bbox=(
                    min(g.bbox[0] for g in inked),
                    min(g.bbox[1] for g in inked),
                    max(g.bbox[2] for g in inked),
                    max(g.bbox[3] for g in inked),
                ),
                text=_squash("".join(parts)),
                italic=2 * italic_chars > sum(len(g.text.strip()) for g in inked),
            )
        )
    lines.sort(key=lambda ln: (ln.page, ln.bbox[1], ln.bbox[0]))
    return lines


def _line_right_of(box: Glyph, lines: list[_Line]) -> _Line | None:
    """The text line sharing the box's row and starting just right of it."""
    best: _Line | None = None
    best_overlap = 0.0
    for ln in lines:
        if ln.page != box.page:
            continue
        gap = ln.bbox[0] - box.bbox[2]
        if ln.bbox[0] <= box.center[0] or gap > _MAX_LABEL_GAP:
            continue
        overlap = min(ln.bbox[3], box.bbox[3]) - max(ln.bbox[1], box.bbox[1])
        if overlap >= 0.5 * (ln.bbox[3] - ln.bbox[1]) and overlap > best_overlap:
            best, best_overlap = ln, overlap
    return best


def _join_lines(lines: list[_Line]) -> str:
    """Join wrapped lines; a line-end hyphen keeps the word in one piece."""
    out = ""
    for ln in lines:
        if not out:
            out = ln.text
        elif re.search(r"\w-$", out) and ln.text[:1].islower():
            out += ln.text
        else:
            out += " " + ln.text
    return out


def build_entries(glyphs: list[Glyph]) -> tuple[list[ChecklistEntry], int]:
    """Associate checkboxes, marks, labels and text purely by geometry.

    ``glyphs`` must already exclude the legend and footnote regions. Returns
    the labelled entries in reading order and the number of checkboxes that
    have no recognisable item label to their right.
    """
    boxes = [g for g in glyphs if g.text.strip() == BOX_CHAR]
    marks: dict[int, list[Glyph]] = {id(b): [] for b in boxes}
    text_glyphs: list[Glyph] = []
    for g in glyphs:
        if g.text.strip() == BOX_CHAR:
            continue
        owner = next((b for b in boxes if b.page == g.page and _contains(b.bbox, g.center)), None)
        if owner is None:
            text_glyphs.append(g)
        elif g.text.strip():
            marks[id(owner)].append(g)

    lines = _build_lines(text_glyphs)
    unlabelled = 0
    for box in boxes:
        line = _line_right_of(box, lines)
        if line is not None:
            line.boxes.append(box)
        if line is None or not _LABEL_RE.match(line.text):
            unlabelled += 1

    entries: list[ChecklistEntry] = []
    for i, line in enumerate(lines):
        label_match = _LABEL_RE.match(line.text)
        if not line.boxes or label_match is None:
            continue
        # The item's text runs until the next line that carries a checkbox.
        block = [line]
        for nxt in lines[i + 1 :]:
            if nxt.boxes:
                break
            block.append(nxt)

        warnings: list[str] = []
        label = label_match.group(1)

        mark_glyphs = sorted((m for b in line.boxes for m in marks[id(b)]), key=lambda m: m.bbox[0])
        mark_text = "".join(m.text.strip() for m in mark_glyphs)
        if len(line.boxes) > 1:
            answer = Answer.UNPARSED
            warnings.append(f"{label}: {len(line.boxes)} checkboxes on the label line")
        elif not mark_glyphs:
            answer = Answer.UNPARSED
            warnings.append(f"{label}: checkbox left unanswered (no mark inside the box)")
        elif mark_text in _MARK_ANSWERS:
            answer = _MARK_ANSWERS[mark_text]
        else:
            answer = Answer.UNPARSED
            warnings.append(
                f"{label}: conflicting or unrecognised marks in checkbox: {mark_text!r}"
            )

        split = next((k for k, ln in enumerate(block) if ln.italic), len(block))
        question = _join_lines(block[:split])[label_match.end() :].strip()
        response: str | None = _join_lines(block[split:]) or None
        if response is not None and _LEFT_BLANK_RE.fullmatch(response):
            response = None

        raw_lines = [ln.text for ln in block]
        raw_lines[0] = f"{BOX_CHAR * len(line.boxes)}{mark_text} {raw_lines[0]}"
        entries.append(
            ChecklistEntry(
                label=label,
                answer=answer,
                question_text=question,
                response=response,
                raw_text="\n".join(raw_lines),
                warnings=tuple(warnings),
            )
        )
    return entries, unlabelled


def _page_glyphs(page: pymupdf.Page) -> list[Glyph]:
    glyphs: list[Glyph] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                glyphs.append(
                    Glyph(
                        page=page.number,
                        bbox=tuple(span["bbox"]),
                        text=span["text"],
                        size=span["size"],
                        italic=bool(span["flags"] & pymupdf.TEXT_FONT_ITALIC),
                        baseline=span["origin"][1],
                    )
                )
    return glyphs


def _excluded_zones(page: pymupdf.Page) -> list[BBox]:
    """Regions that hold no answers: the shaded legend box and the footnotes."""
    zones: list[BBox] = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if drawing.get("fill") is not None and rect.height > 1.0:
            zones.append(tuple(rect))
        elif rect.height <= 1.0 and 0 < rect.width < _FOOTNOTE_RULE_MAX_WIDTH * page.rect.width:
            zones.append((0.0, rect.y0, page.rect.width, page.rect.height))
    return zones


def _checklist_version(text: str) -> tuple[str, list[str]]:
    match = _VERSION_RE.search(text)
    if match:
        return f"ARR Responsible NLP Checklist ({match.group(1)} subset)", []
    warnings = ["checklist version footer not found"]
    if _CHECKLIST_TITLE in text:
        return "ARR Responsible NLP Checklist (unknown version)", warnings
    warnings.append(f"document is not titled {_CHECKLIST_TITLE!r}")
    return "unknown", warnings


def read_entries(pdf_path: str | Path) -> tuple[list[ChecklistEntry], int, str, list[str]]:
    """Read every labelled checkbox of a checklist PDF.

    Returns ``(entries, unlabelled_box_count, checklist_version, warnings)``.
    """
    glyphs: list[Glyph] = []
    texts: list[str] = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            zones = _excluded_zones(page)
            page_glyphs = _page_glyphs(page)
            texts.extend(g.text for g in page_glyphs)
            glyphs.extend(g for g in page_glyphs if not any(_contains(z, g.center) for z in zones))
    version, warnings = _checklist_version(_squash(" ".join(texts)))
    entries, unlabelled = build_entries(glyphs)
    return entries, unlabelled, version, warnings


# --------------------------------------------------------------------------
# Section pointer normalisation
# --------------------------------------------------------------------------

_NUM = r"\d{1,2}(?:\.\d{1,2}){0,3}"
_LET = r"[A-Z](?:\.\d{1,2}){0,3}"
_DOTTED_LET = r"[A-Z](?:\.\d{1,2}){1,3}"
# A reference ends where no further label characters follow, or where a response
# glues the next pointer on without a space ("Section3Section: Ethical ...").
_END = r"(?:(?!\.?[\w%])|(?=Section|Appendix))"
_SEP = r"(?:\s*[,;/]\s*(?:(?:and|&)\s+)?|\s+and\s+|\s*&\s*|\s*\+\s*)"
_RANGE = r"(?:\s*[-–—]\s*|\s+(?:to|through)\s+)"


def _run(first: str, rest: str) -> str:
    return rf"{first}{_END}(?:(?:{_SEP}|{_RANGE})(?:{rest}){_END})*"


_REF = rf"(?:{_NUM}|{_LET})"
_FLOAT_LABEL = r"(?:[A-Z]\.?)?\d{1,3}(?:\.\d{1,2})?"
_TITLE_WORD = r"[A-Z][A-Za-z]+(?:-[A-Za-z]+)*"
_TITLE = rf"{_TITLE_WORD}(?:\s+(?:(?:and|of|the|for|on|in|with|to|&)\s+)*{_TITLE_WORD})*"
# Section titles that are usually unnumbered, so authors cite them by name.
_KNOWN_TITLES = (
    r"Limitations?|Ethical Considerations?|Ethics Statement|Ethical Statement|"
    r"Broader Impacts?(?: Statement)?|Acknowledge?ments?"
)
_SECTION_NOUN = r"(?:[Ss]ub)?[Ss]ections?|[Pp]aragraphs?"

_FLOAT_RE = re.compile(
    rf"(?<!\w)(?i:(?P<table>tables?|tabs?\.)|(?P<figure>figures?|figs?\.?))\s*"
    rf"(?P<run>{_run(_FLOAT_LABEL, _FLOAT_LABEL)})"
)
_SECTION_RE = re.compile(
    rf"(?<!\w)(?i:(?:sub)?sections?|sects?\.?|secs?\.?|§{{1,2}})\s*(?P<run>{_run(_REF, _REF)})"
)
_APPENDIX_RE = re.compile(
    rf"(?<!\w)(?i:appendix|appendices|app(?:s|x)?\.)\s*(?P<run>{_run(_LET, _REF)})"
)
# A heading quoted as printed: "4.2 Implementation Details", "B Data Construction".
_HEADING_RE = re.compile(
    rf"(?:^|(?<=[,;])|(?<=\sand))\s*(?P<ref>{_REF}){_END}\s+{_TITLE}(?=\s*(?:[,;.]|and\b|$))"
)
_QUOTED_TITLE_RE = re.compile(
    r"(?<!\w)(?i:section|appendix)\s*(?i:(?:titled|named|called|entitled|on)\s+|:\s*)?"
    r"[\"“'‘](?P<title>[^\"”'’\n]{3,80})[\"”'’]"
)
_KNOWN_TITLE_RE = re.compile(rf"(?<![\w-])(?P<title>{_KNOWN_TITLES})(?![\w-])")
_BARE_APPENDIX_RE = re.compile(r"(?<!\w)(?i:appendix|appendices)(?!\w)")
_DOTTED_RUN_RE = re.compile(rf"(?<![\w.-])(?P<run>{_run(_DOTTED_LET, _DOTTED_LET)})")
_BARE_RUN_RE = re.compile(rf"(?<![\w.-])(?P<run>{_run(_REF, _REF)})")
_RUN_TOKEN_RE = re.compile(rf"(?P<range>{_RANGE})?(?P<ref>(?:{_REF}|{_FLOAT_LABEL})){_END}")
_WORDY_PARENS_RE = re.compile(r"\([^()\d]*\)")
# What may surround bare references in a response that is nothing but a pointer.
_POINTER_ONLY_RE = re.compile(
    r"(?:\s|[.,;:()&+–—-]"
    r"|(?i:\b(?:see|in|the|and|also|both|cf|to|through|please|refer|main|paper|text|body)\b)"
    rf"|{_REF}{_END})*"
)
# Capitalised words next to "section" that are not the start of a title.
_NOT_A_TITLE = (
    r"(?!(?i:a|an|the|this|that|these|those|our|their|its|each|every|same|separate|dedicated"
    r"|final|last|first|next|previous|following|main|please|see|in|yes|no|we|it|section"
    r"|appendix)\b)"
)
_SECTION_TITLE_RE = re.compile(rf"(?<!\w)Section\s+(?P<title>{_NOT_A_TITLE}{_TITLE})")
_TITLE_SECTION_RE = re.compile(
    rf"(?<![\w-])(?:(?P<title>{_NOT_A_TITLE}{_TITLE})|(?P<known>(?i:{_KNOWN_TITLES})))"
    rf"\s+(?:{_SECTION_NOUN})\b"
)


@dataclass(frozen=True, slots=True)
class SectionRef:
    """A section pointer found in free text: ``text[start:end]`` -> ``ids``."""

    start: int
    end: int
    ids: tuple[str, ...]


def slugify(title: str) -> str:
    """Lowercase hyphen slug; the same rule pdf_parser applies to unnumbered headings."""
    return re.sub(r"[^\w]+", "-", title.casefold()).strip("-")


def _expand_range(lo: str, hi: str) -> list[str]:
    """``3``-``5`` -> 3,4,5; ``A.2``-``A.4`` -> A.2,A.3,A.4; ``B``-``D`` -> B,C,D."""
    if len(lo) == 1 and len(hi) == 1 and lo.isalpha() and hi.isalpha() and lo < hi:
        return [chr(c) for c in range(ord(lo), ord(hi) + 1)]
    *lo_head, lo_tail = lo.split(".")
    *hi_head, hi_tail = hi.split(".")
    # "A.1-3" abbreviates "A.1-A.3".
    same_parent = lo_head == hi_head or (lo_head and not hi_head)
    if same_parent and lo_tail.isdigit() and hi_tail.isdigit():
        first, last = int(lo_tail), int(hi_tail)
        if first < last <= first + 25:
            return [".".join([*lo_head, str(n)]) for n in range(first, last + 1)]
    return [lo, hi]


def _run_ids(run: str) -> list[str]:
    ids: list[str] = []
    for tok in _RUN_TOKEN_RE.finditer(run):
        ref = tok.group("ref")
        if tok.group("range") and ids:
            ids.extend(_expand_range(ids.pop(), ref))
        else:
            ids.append(ref)
    return ids


def find_section_refs(text: str) -> list[SectionRef]:
    """Locate section pointers in a checklist response, in order of appearance.

    Keyword-anchored pointers (``Section 4.2``, ``Appendix A``, ``Table 2``),
    dotted appendix labels (``A.6.1``) and section titles are accepted
    anywhere. Bare numbers and letters (``4.1 and F``) count only when the
    whole response is a pointer list, so prose numbers never become ids.
    """
    refs: list[SectionRef] = []
    masked = text

    def take(pattern: re.Pattern[str], ids_of: Callable[[re.Match[str]], list[str]]) -> None:
        nonlocal masked
        for m in pattern.finditer(masked):
            ids = tuple(i for i in ids_of(m) if i)
            if ids:
                start = m.end() - len(m.group().lstrip())
                refs.append(SectionRef(start, m.end(), ids))
                masked = masked[: m.start()] + " " * (m.end() - m.start()) + masked[m.end() :]

    def float_ids(m: re.Match[str]) -> list[str]:
        kind = "table" if m.group("table") else "figure"
        return [f"{kind}-{label}" for label in _run_ids(m.group("run"))]

    take(_FLOAT_RE, float_ids)
    take(_SECTION_RE, lambda m: _run_ids(m.group("run")))
    take(_APPENDIX_RE, lambda m: _run_ids(m.group("run")))
    take(_HEADING_RE, lambda m: [m.group("ref")])
    take(_QUOTED_TITLE_RE, lambda m: [slugify(m.group("title"))])
    take(_SECTION_TITLE_RE, lambda m: [slugify(m.group("title"))])
    take(_TITLE_SECTION_RE, lambda m: [slugify(m.group("title") or m.group("known"))])
    take(_KNOWN_TITLE_RE, lambda m: [slugify(m.group("title"))])
    take(_BARE_APPENDIX_RE, lambda m: ["appendix"])
    take(_DOTTED_RUN_RE, lambda m: _run_ids(m.group("run")))

    remainder = _WORDY_PARENS_RE.sub(lambda m: " " * len(m.group()), masked)
    if _POINTER_ONLY_RE.fullmatch(remainder):
        masked = remainder
        take(_BARE_RUN_RE, lambda m: _run_ids(m.group("run")))

    refs.sort(key=lambda r: r.start)
    return refs


def _flatten(refs: list[SectionRef]) -> list[str]:
    return list(dict.fromkeys(i for r in refs for i in r.ids))


def normalize_section_refs(raw: str) -> list[str]:
    """Map a free-text section pointer to section ids (deduped, in order).

    ``Section 4.2`` -> ``4.2``; ``Appendix A`` -> ``A``; ``4.1 and F`` ->
    ``4.1``, ``F``; ``Sections 3-5`` -> ``3``, ``4``, ``5``; ``Table 2`` ->
    ``table-2``; ``Limitations section`` -> ``limitations``.
    """
    return _flatten(find_section_refs(raw))
