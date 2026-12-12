"""Extract paragraph spans and sections from ACL-style manuscript PDFs.

Bboxes come from PyMuPDF's text blocks: PDF page points with a top-left
origin in the unrotated, crop-relative page space. For a rotated page this
is ``page.rect * page.derotation_matrix``, not the displayed ``page.rect``.
Apply ``page.rotation_matrix`` to overlay a rotated rendering.

Review-mode PDFs print a line-number ruler beside each column. It is removed
before blocks are formed, so a review copy parses like the same pages
without it (see ``_without_ruler``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import pymupdf

from .schemas import BBox, ParsedManuscript, Section, TextSpan

_TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
_NUMBERED = re.compile(r"^([1-9]\d{0,2}|[A-Z])((?:\.\d+)*)(\.?)\s+(.+)$")
_UNNUMBERED = {
    "abstract", "introduction", "background", "related work", "discussion", "conclusion",
    "conclusions", "limitations", "ethical considerations", "ethics statement", "broader impact",
    "broader impacts", "references", "bibliography", "acknowledgments", "acknowledgements",
}
_PAGE_NUMBER = re.compile(r"(?:page\s+)?\d+(?:\s+(?:of|/)\s+\d+)?", re.IGNORECASE)
_LINE_NUMBER = re.compile(r"\d{1,5}")
_CAPTION = re.compile(r"^(?:Table|Figure)\s+\d+[.:]", re.IGNORECASE)
_WORD_BEFORE_HYPHEN = re.compile(r"[^\W\d_]{2,}[-\u00ad]$")
_WORD_CONTINUATION = re.compile(r"[^\W\d_]{2,}")
# A continuation line may start right of the line before it by a hanging indent
# (reference lists), in multiples of the font size.
_HANGING_INDENT_EM = 1.5


@dataclass(frozen=True, slots=True)
class _Line:
    text: str
    x: float
    baseline: float
    size: float
    font: str
    bold_chars: int
    chars: int
    horizontal: bool

    @property
    def bold(self) -> bool:
        return self.bold_chars >= 0.7 * self.chars


@dataclass(frozen=True, slots=True)
class _Block:
    bbox: BBox
    lines: list[_Line]
    text: str
    fused_columns: bool
    # Offsets in `text` where a line-end hyphen was dropped to rejoin a word.
    hyphen_joins: tuple[int, ...]
    in_figure: bool

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


@dataclass(frozen=True, slots=True)
class _Page:
    width: float
    height: float
    blocks: list[_Block]
    font_counts: Counter[int]


def _extract(page: pymupdf.Page, raw_blocks: list[dict], rulers: list[_Ruler]) -> _Page:
    bounds = page.rect * page.derotation_matrix
    if rulers:
        raw_blocks = _without_ruler(page, raw_blocks, rulers)
    figures = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
    figures.extend(page.cluster_drawings())
    figures = [r for r in figures if r.width >= 0.1 * bounds.width and r.height >= 24
               and r.get_area() < 0.55 * bounds.get_area()]
    font_counts: Counter[int] = Counter()
    blocks = []
    for raw in raw_blocks:
        if raw["type"] != 0:
            continue
        lines: list[_Line] = []
        fused_columns = False
        previous_bbox = None
        first_bbox = None
        for line in raw["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            if not spans:
                continue
            bold_chars = chars = strongest = 0
            font = spans[0]["font"]
            for s in spans:
                count = len(s["text"].strip())
                chars += count
                if s["flags"] & pymupdf.TEXT_FONT_BOLD:
                    bold_chars += count
                    if count > strongest:
                        strongest = count
                        font = s["font"]
                elif not s["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT:
                    font_counts[round(s["size"])] += count
            x, baseline = spans[0]["origin"]
            size = max(s["size"] for s in spans)
            if first_bbox is None:
                first_bbox = pymupdf.Rect(line["bbox"])
            horizontal = line["dir"][0] > 0.99
            if (
                previous_bbox is not None and horizontal and lines[-1].horizontal
                and abs(lines[-1].baseline - baseline) <= 1.5
            ):
                prev = lines.pop()
                left, right = sorted((previous_bbox, line["bbox"]))
                if (
                    left[0] < 0.36 * bounds.width <= right[0]
                    and right[0] - left[2] >= 0.015 * bounds.width
                    and min(left[2] - left[0], right[2] - right[0]) >= 0.12 * bounds.width
                ):
                    # Keep the original block geometry even when MuPDF fused two columns.
                    fused_columns = True
                # pdfTeX emits heading labels and titles on separate lines at the same y.
                before, after = (prev.text, text) if prev.x <= x else (text, prev.text)
                lines.append(_Line(f"{before} {after}", min(prev.x, x), prev.baseline,
                                   max(prev.size, size), prev.font if prev.bold_chars > bold_chars else font,
                                   prev.bold_chars + bold_chars, prev.chars + chars, True))
            else:
                lines.append(_Line(text, x, baseline, size, font, bold_chars, chars, horizontal))
            previous_bbox = line["bbox"]
        if first_bbox is not None:
            in_figure = any(r.contains(first_bbox) for r in figures)
            text, joins = _join_lines(lines)
            blocks.append(_Block(raw["bbox"], lines, text, fused_columns, joins, in_figure))
    return _Page(bounds.width, bounds.height, blocks, font_counts)


def _in_link(text: str) -> bool:
    """Whether the last word of ``text`` is part of a link."""
    word = text.rsplit(None, 1)[-1].casefold()
    return "://" in word or word.lstrip("(<[\"\u201c").startswith("www.")


def _join_lines(lines: list[_Line]) -> tuple[str, tuple[int, ...]]:
    """The block's text, and the offsets where a line-end hyphen was dropped.

    The hyphen may have been part of a compound ("weakly-supervised"); callers
    that search for the text can put it back at those offsets. A hyphen
    ending part of a link is kept: links have no line-break hyphens.
    """
    text = lines[0].text
    joins: list[int] = []
    for prev, line in zip(lines, lines[1:]):
        size = max(prev.size, line.size)
        # Only plausible letter-to-letter continuations on adjacent physical rows.
        if (
            prev.horizontal and line.horizontal
            and 0 < line.baseline - prev.baseline <= 1.7 * size
            and line.x <= prev.x + max(2.0, _HANGING_INDENT_EM * size)
            and _WORD_BEFORE_HYPHEN.search(prev.text)
            and line.text[0].islower() and _WORD_CONTINUATION.match(line.text)
        ):
            if not _in_link(prev.text):
                text = text[:-1]
                joins.append(len(text))
        else:
            text += " "
        text += line.text
    return text, tuple(joins)


def _margin_key(page: _Page, block: _Block) -> tuple[str, str, int] | None:
    _, y0, _, y1 = block.bbox
    if block.height <= 0.045 * page.height:
        if y1 <= 0.085 * page.height:
            return "top", block.text, round(block.lines[0].size)
        if y0 >= 0.92 * page.height:
            return "bottom", block.text, round(block.lines[0].size)
    return None


def _line_text(line: dict) -> str:
    return "".join(s["text"] for s in line["spans"]).strip()


def _line_size(line: dict) -> float:
    return max(s["size"] for s in line["spans"])


def _ruler_runs(blocks: list[dict], width: float, height: float) -> set[tuple[int, int]]:
    """Lines of a page that form runs of a line-number ruler.

    A run is three consecutive numbers stacked in an outer margin, in one
    font size and aligned on one edge, as lineno prints them.
    """
    sides: tuple[list[tuple[float, int, dict, tuple[int, int]]], ...] = ([], [])
    for b, block in enumerate(blocks):
        if block["type"] != 0:
            continue
        for l, line in enumerate(block["lines"]):
            x0, y0, x1, _ = line["bbox"]
            if (x1 >= 0.09 * width and x0 <= 0.91 * width) or line["dir"][0] < 0.99:
                continue
            text = _line_text(line)
            if _LINE_NUMBER.fullmatch(text):
                sides[int(x0 > 0.91 * width)].append((y0, int(text), line, (b, l)))
    runs = set()
    for numbers in sides:
        numbers.sort(key=lambda n: (n[0], n[1]))
        for a, b, c in zip(numbers, numbers[1:], numbers[2:]):
            boxes = [n[2]["bbox"] for n in (a, b, c)]
            if (
                a[1] + 1 == b[1] == c[1] - 1 and a[0] < b[0] < c[0] <= a[0] + 0.09 * height
                and max(_line_size(n[2]) for n in (a, b, c)) - min(_line_size(n[2]) for n in (a, b, c)) <= 0.5
                and any(max(box[i] for box in boxes) - min(box[i] for box in boxes) <= 1.5 for i in (0, 2))
            ):
                runs.update((a[3], b[3], c[3]))
    return runs


@dataclass(frozen=True, slots=True)
class _Ruler:
    """A column of line numbers on one side of the text."""

    left: bool
    x0: float
    x1: float
    size: float
    # The edge of the text column facing the ruler: beyond it lies the margin.
    edge: float

    def overlaps(self, bbox: BBox) -> bool:
        return bbox[0] < self.x1 and bbox[2] > self.x0

    def beyond_text(self, bbox: BBox) -> bool:
        return bbox[2] <= self.edge if self.left else bbox[0] >= self.edge

    def numbers(self, line: dict) -> bool:
        # Matching by side and font size, not the exact x range, also catches
        # wider numbers (1000 after 999) that only occur in short runs.
        return (
            line["dir"][0] > 0.99 and self.overlaps(line["bbox"]) and self.beyond_text(line["bbox"])
            and abs(_line_size(line) - self.size) <= 0.5 and bool(_LINE_NUMBER.fullmatch(_line_text(line)))
        )


def _rulers(pages: list[tuple[pymupdf.Rect, list[dict]]]) -> dict[int, list[_Ruler]]:
    """The document's line-number columns by page width, at most one per side.

    A ruler shows up as runs of consecutive numbers in the outer margins. Its
    position, learned over all pages of one width, also catches runs too short
    to recognise alone (a column with one or two lines beside a float).
    """
    found: dict[int, tuple[list[dict], list[dict]]] = {}
    for bounds, blocks in pages:
        for b, l in _ruler_runs(blocks, bounds.width, bounds.height):
            line = blocks[b]["lines"][l]
            found.setdefault(round(bounds.width), ([], []))[int(line["bbox"][0] > bounds.width / 2)].append(line)
    rulers: dict[int, list[_Ruler]] = {}
    for width, sides in found.items():
        for left, numbers in zip((True, False), sides):
            if not numbers:
                continue
            x0 = min(line["bbox"][0] for line in numbers) - 1
            x1 = max(line["bbox"][2] for line in numbers) + 1
            size = Counter(round(_line_size(line), 1) for line in numbers).most_common(1)[0][0]
            # Justified lines start (or end) at the column edge: take the
            # outermost position that a fair share of lines agree on.
            edges = [
                line["bbox"][0] if left else line["bbox"][2]
                for bounds, blocks in pages if round(bounds.width) == width
                for block in blocks if block["type"] == 0 for line in block["lines"]
                if (x1 < line["bbox"][0] < width / 2 if left else width / 2 < line["bbox"][2] < x0)
            ]
            edge = x1 if left else x0
            if edges:
                counts = Counter(round(e) for e in edges)
                common = [k for k, n in counts.items() if n >= 0.05 * len(edges)]
                k = min(common) if left else max(common)
                near = [e for e in edges if round(e) == k]
                edge = min(near) if left else max(near)
            rulers.setdefault(width, []).append(_Ruler(left, x0, x1, size, edge))
    return rulers


def _union(boxes: Iterable[BBox]) -> BBox:
    x0s, y0s, x1s, y1s = zip(*boxes)
    return min(x0s), min(y0s), max(x1s), max(y1s)


def _cuts(line: dict) -> list[pymupdf.Rect]:
    # The middle half of each glyph run, across the writing direction: it
    # cuts every glyph of the line but none of the lines beside it, whose
    # boxes may overlap the line's box slightly.
    cuts = []
    for span in line["spans"]:
        if not span["text"].strip():
            continue
        x0, y0, x1, y1 = span["bbox"]
        if abs(line["dir"][0]) >= abs(line["dir"][1]):
            pad = (y1 - y0) / 4
            cuts.append(pymupdf.Rect(x0, y0 + pad, x1, y1 - pad))
        else:
            pad = (x1 - x0) / 4
            cuts.append(pymupdf.Rect(x0 + pad, y0, x1 - pad, y1))
    return cuts


def _next_to(a: pymupdf.Rect, b: pymupdf.Rect) -> bool:
    """Whether two lines can belong to one note: side by side or stacked."""
    height = min(a.height, b.height)
    shared_y = min(a.y1, b.y1) - max(a.y0, b.y0)
    shared_x = min(a.x1, b.x1) - max(a.x0, b.x0)
    return (shared_y > height / 2 and -shared_x <= height) or (-shared_y < height and shared_x > 0)


def _without_ruler(page: pymupdf.Page, blocks: list[dict], rulers: list[_Ruler]) -> list[dict]:
    """``blocks`` as MuPDF forms them on the page without its ruler numbers.

    The numbers sit on every line of a column, so MuPDF chains a whole column
    into one block. They are redacted from the in-memory page and the page is
    extracted again, which splits paragraphs as on a page without a ruler.
    Margin notes are redacted too: a note printed over the ruler would be cut
    by the redaction and would still shape the blocks beside it. Note lines,
    and any other line a redaction touches, are taken whole from ``blocks``.
    Returns ``blocks`` unchanged when the page has no ruler numbers.
    """
    numbers = []
    lines: dict[tuple[int, int], dict] = {}
    for b, block in enumerate(blocks):
        if block["type"] != 0:
            continue
        for l, line in enumerate(block["lines"]):
            if any(r.numbers(line) for r in rulers):
                numbers.append(line)
            elif _line_text(line):
                lines[b, l] = line
    if not numbers:
        return blocks
    boxes = {key: pymupdf.Rect(line["bbox"]) for key, line in lines.items()}
    # A note starts in the ruler's column and stays out of the text column;
    # listing or section numbers hanging beside the text join it only when
    # they touch it, and rows of a float that reach into the margin do not.
    side: dict[tuple[int, int], _Ruler | None] = {
        key: r for key, box in boxes.items() for r in rulers if r.overlaps(box) and r.beyond_text(box)
    }
    cuts = [cut for line in numbers for cut in _cuts(line)]
    new_cuts = list(cuts)
    frontier = dict(side)
    while True:
        # Earlier cuts were already tested against every line; test only new ones.
        frontier_cuts = [cut for key in frontier for cut in _cuts(lines[key])]
        cuts += frontier_cuts
        new_cuts += frontier_cuts
        grown: dict[tuple[int, int], _Ruler | None] = {}
        for key, box in boxes.items():
            if key in side:
                continue
            if any(cut.intersects(box) for cut in new_cuts):
                grown[key] = None
                continue
            for other, r in frontier.items():
                if r is not None and r.beyond_text(box) and _next_to(box, boxes[other]):
                    grown[key] = r
                    break
        if not grown:
            break
        side.update(grown)
        frontier = grown
        new_cuts = []
    for cut in cuts:
        page.add_redact_annot(cut * page.rotation_matrix, fill=False, cross_out=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)

    kept = page.get_text("dict", flags=_TEXT_FLAGS)["blocks"]
    # One block per connected group of taken lines (a note, or text printed
    # over the numbers), in reading order within the group.
    groups: list[list[tuple[int, int]]] = []
    for key in side:
        joined = [g for g in groups if any(_next_to(boxes[key], boxes[k]) for k in g)]
        merged = [key] + [k for g in joined for k in g]
        groups = [g for g in groups if g not in joined] + [merged]
    for group in groups:
        group_lines = sorted((lines[k] for k in group),
                             key=lambda ln: (ln["spans"][0]["origin"][1], ln["bbox"][0]))
        kept.append({"type": 0, "bbox": _union(ln["bbox"] for ln in group_lines), "lines": group_lines})
    return kept


def _without_margins(page: _Page, repeated: Counter[tuple[str, str, int]], first_page: bool) -> list[_Block]:
    kept = []
    for b in page.blocks:
        key = _margin_key(page, b)
        if key is not None:
            x0, _, x1, _ = b.bbox
            centered_or_outer = abs((x0 + x1) / 2 - page.width / 2) < 0.08 * page.width or (
                x1 < 0.15 * page.width or x0 > 0.85 * page.width
            )
            if repeated[key] > 1 or (centered_or_outer and _PAGE_NUMBER.fullmatch(b.text)):
                continue
            # ACL Anthology adds publication metadata only to the first page.
            if first_page and key[0] == "bottom" and (
                b.text.startswith("Proceedings of the ") and "Association for Computational Linguistics" in b.text
                or "©" in b.text and b.text.endswith("Association for Computational Linguistics")
            ):
                continue
        kept.append(b)
    return kept


def _title(blocks: list[_Block]) -> tuple[str, set[int], float]:
    if not blocks:
        return "", set(), 0.0
    largest = max(line.size for b in blocks for line in b.lines)
    rows = sorted(
        (line.baseline, line.x, i, line.text)
        for i, b in enumerate(blocks) for line in b.lines if abs(line.size - largest) <= 0.1
    )
    baseline = rows[0][0]
    title = []
    indices = set()
    for y, _, i, text in rows:
        if y - baseline > 1.55 * largest:
            break
        title.append(text)
        indices.add(i)
        baseline = y
    return " ".join(title), indices, largest


def _position(block: _Block) -> tuple[float, float]:
    return block.bbox[1], block.bbox[0]


def _gutter(blocks: list[_Block], width: float) -> tuple[float, float] | None:
    # Repeated right-column left edges are a stronger signal than individual
    # paragraph ends, which vary with justification. Require evidence beside
    # that edge, not just more deeply indented text farther down the page.
    body = [b for b in blocks if 0.08 * width <= b.width <= 0.49 * width]
    left_candidates = [b for b in body if b.bbox[0] < 0.36 * width]
    best = None
    best_score = 0.0
    for start in sorted({b.bbox[0] for b in body if 0.36 * width <= b.bbox[0] <= 0.74 * width}):
        right = [b for b in body if start <= b.bbox[0] <= start + 0.025 * width]
        left = [b for b in left_candidates if b.bbox[2] + 3 <= start]
        if not left or not right:
            continue
        if (max(b.bbox[3] for b in left) <= min(b.bbox[1] for b in right)
                or max(b.bbox[3] for b in right) <= min(b.bbox[1] for b in left)):
            continue
        score = min(sum(b.width for b in left), sum(b.width for b in right))
        if score > best_score:
            best = max(b.bbox[2] for b in left), start
            best_score = score
    return best


def _reading_order(
    blocks: list[_Block], width: float, title_blocks: set[int]
) -> tuple[list[_Block], bool]:
    ambiguous = any(block.fused_columns for block in blocks)
    gutter = _gutter([b for i, b in enumerate(blocks) if i not in title_blocks], width)
    if gutter is None:
        # Short isolated labels need no warning, but substantial staggered
        # text on both sides of the page may conceal a column break.
        left = any(b.bbox[0] < 0.32 * width and b.bbox[2] < 0.55 * width
                   and b.height > 1.6 * b.lines[0].size for b in blocks)
        right = any(b.bbox[0] >= 0.42 * width and b.height > 1.6 * b.lines[0].size for b in blocks)
        return sorted(blocks, key=_position), ambiguous or (left and right)

    left_edge, right_edge = gutter
    middle = (left_edge + right_edge) / 2
    ordered: list[_Block] = []
    columns: tuple[list[_Block], list[_Block]] = ([], [])
    in_front_matter = False
    for i, block in sorted(enumerate(blocks), key=lambda pair: _position(pair[1])):
        x0, _, x1, _ = block.bbox
        centered = x0 < middle < x1 and abs((x0 + x1) / 2 - width / 2) < 0.08 * width
        spans_both = (
            x0 <= middle - 0.12 * width
            and x1 >= max(right_edge + 0.09 * width, middle + 0.12 * width)
        )
        if i in title_blocks:
            in_front_matter = True
        if (
            i in title_blocks or spans_both
            or (centered and (in_front_matter or _CAPTION.match(block.text)))
        ):
            if any(b.bbox[3] > block.bbox[1] + 2 for column in columns for b in column):
                ambiguous = True
            ordered.extend(columns[0])
            ordered.extend(columns[1])
            ordered.append(block)
            columns = ([], [])
            continue
        in_front_matter = False
        if x0 >= right_edge - 3:
            columns[1].append(block)
        elif x1 <= middle or (x0 <= left_edge and x1 <= right_edge - 3):
            columns[0].append(block)
        else:
            ambiguous = True
            columns[int((x0 + x1) / 2 > middle)].append(block)
    ordered.extend(columns[0])
    ordered.extend(columns[1])
    return ordered, ambiguous


def _heading(block: _Block, body_size: int) -> tuple[str | None, str] | None:
    first = block.lines[0]
    text = first.text.rstrip(":").strip()
    if (
        block.in_figure or not first.horizontal or first.size < 0.9 * body_size
        or not (first.bold or first.size > body_size + 0.6)
    ):
        return None
    if text.casefold() in _UNNUMBERED:
        return None, text
    match = _NUMBERED.fullmatch(first.text)
    if match is None:
        return None
    root, suffix, trailing_dot, title = match.groups()
    if not title[0].isalpha() or (trailing_dot and not suffix and len(block.lines) > 1
                                   and first.size <= body_size + 0.6):
        # Body-size enumerated lists are not top-level sections.
        return None
    parts = [title]
    for prev, line in zip(block.lines, block.lines[1:]):
        if not (line.bold == first.bold and abs(line.size - first.size) <= 0.3
                and line.x > first.x + 4 and 0 < line.baseline - prev.baseline <= 1.5 * first.size):
            break
        parts.append(line.text)
    return root + suffix, " ".join(parts)


def _generic_heading(block: _Block, styles: set[tuple[str, float]]) -> str | None:
    first = block.lines[0]
    text = first.text
    if (
        not block.in_figure and first.horizontal and first.bold and len(block.lines) == 1
        and len(text) <= 72 and text[0].isupper() and text[-1].isalpha()
        and not _NUMBERED.match(text) and not _CAPTION.match(text)
        and any(first.font == font and abs(first.size - size) <= 0.3 for font, size in styles)
        and all(word[0].isupper() or word in {"a", "an", "and", "&", "for", "in", "of", "on", "or", "the", "to", "with"}
                for word in text.split())
    ):
        return text
    return None


def _number_key(label: str) -> tuple[int, ...]:
    root, *parts = label.split(".")
    # Alphabetic appendices follow all numbered main sections.
    return (ord(root) + 1000 if root.isalpha() else int(root), *(int(part) for part in parts))



def _new_section(
    label: str | None, title: str, page: int, known: dict[str, Section], last: dict[str, int],
    last_number: tuple[int, ...], current: Section,
) -> Section | None:
    if label is None:
        slug = re.sub(r"[^\w]+", "-", title.casefold()).strip("-")
        section_id = slug
        suffix = 2
        while section_id in known:
            section_id = f"{slug}-{suffix}"
            suffix += 1
        return Section(section_id=section_id, title=title, level=1, start_page=page, span_ids=[])

    if label in known:
        current.warnings.append(f"page {page}: rejected duplicate section number {label}")
        return None
    if _number_key(label) < last_number:
        current.warnings.append(f"page {page}: rejected backwards section number {label}")
        return None
    parent, _, leaf = label.rpartition(".")
    number = int(leaf) if leaf.isdecimal() else ord(leaf) - ord("A") + 1
    sequence = parent if parent else "appendices" if leaf.isalpha() else "numbered"
    expected = last.get(sequence, 0) + 1
    warnings = []
    if parent and parent not in known:
        warnings.append(f"missing parent section {parent}")
    if number != expected:
        warnings.append(f"unexpected numbering: {label} (expected sibling {expected})")
    last[sequence] = number
    return Section(section_id=label, title=title, level=label.count(".") + 1,
                   start_page=page, span_ids=[], warnings=warnings)


def parse_manuscript(pdf_path: str | Path, paper_id: str) -> ParsedManuscript:
    """Extract manuscript evidence spans and flag uncertain page layouts."""
    path = Path(pdf_path)
    with path.open("rb") as source:
        source_hash = file_digest(source, "sha256").hexdigest()
    warnings = []
    pages = []
    with pymupdf.open(path) as doc:
        raw_pages = [(page.rect * page.derotation_matrix, page.get_text("dict", flags=_TEXT_FLAGS)["blocks"])
                     for page in doc]
        rulers = _rulers(raw_pages)
        for page, (bounds, raw_blocks) in zip(doc, raw_pages):
            if page.rotation:
                warnings.append(f"page {page.number + 1}: rotated {page.rotation} degrees; bboxes are unrotated")
            pages.append(_extract(page, raw_blocks, rulers.get(round(bounds.width), [])))

    repeated: Counter = Counter()
    for page in pages:
        repeated.update({k for b in page.blocks if (k := _margin_key(page, b)) is not None})
    # Measure body text before the References: long small-print appendices
    # would otherwise make every body line look like a large heading.
    refs_page = next((i for i, page in enumerate(pages) if any(
        b.lines[0].text.rstrip(":").strip().casefold() in {"references", "bibliography"}
        for b in page.blocks)), None)
    font_counts = sum((page.font_counts for page in pages[:refs_page or None]), Counter())
    body_size = font_counts.most_common(1)[0][0] if font_counts else 0
    current = Section(section_id="front", title="Front Matter", level=0, start_page=1, span_ids=[])
    known: dict[str, Section] = {}
    last: dict[str, int] = {}
    last_number: tuple[int, ...] = ()
    spans = []
    title = ""
    ordered_pages = []
    heading_styles: set[tuple[str, float]] = set()
    for page_number, page in enumerate(pages, 1):
        blocks = _without_margins(page, repeated, page_number == 1)
        title_blocks: set[int] = set()
        front_end = 0.0
        if page_number == 1:
            title, title_blocks, title_size = _title(blocks)
            if title_size < body_size + 2:
                title_blocks = set()
            else:
                front_end = min(
                    (b.bbox[1] for b in blocks
                     if b.lines[0].text.casefold().rstrip(":") == "abstract" and _heading(b, body_size)),
                    default=0.0,
                )
        ordered, ambiguous = _reading_order(blocks, page.width, title_blocks)
        if ambiguous:
            warnings.append(f"page {page_number}: ambiguous column layout")
        candidates = []
        for block in ordered:
            in_front = block.bbox[1] < front_end
            heading = None if in_front else _heading(block, body_size)
            if heading is not None and (heading[0] is None or "." not in heading[0]):
                first = block.lines[0]
                if first.bold:
                    heading_styles.add((first.font, first.size))
            candidates.append((block, in_front, heading))
        ordered_pages.append(candidates)

    for page_number, candidates in enumerate(ordered_pages, 1):
        for index, (block, in_front, heading) in enumerate(candidates):
            if heading is None and not in_front and (generic := _generic_heading(block, heading_styles)):
                heading = None, generic
            if heading is not None:
                accepted = _new_section(*heading, page_number, known, last, last_number, current)
                if accepted is not None:
                    current = accepted
                    if heading[0] is not None:
                        last_number = _number_key(heading[0])
            known.setdefault(current.section_id, current)
            span_id = f"p{page_number}-b{index}"
            current.span_ids.append(span_id)
            spans.append(TextSpan(span_id=span_id, page=page_number, section_id=current.section_id,
                                  section_title=current.title, text=block.text, bbox=block.bbox,
                                  reading_order=len(spans), hyphen_joins=list(block.hyphen_joins)))
    return ParsedManuscript(paper_id=paper_id, title=title, num_pages=len(pages),
                            sections=list(known.values()), spans=spans, parse_warnings=warnings,
                            source_hash=source_hash)
