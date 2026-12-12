"""Extract raw PyMuPDF facts from a manuscript PDF for deterministic pre-checks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import pymupdf
from pydantic import Field, field_validator

from arrcheck.schemas import BBox, StrictModel

_EXCLUDED_ANNOT_KINDS = frozenset({"Link", "Widget"})
_NEAR_WHITE_THRESHOLD = 0.95
_WORD_GAP_FACTOR = 0.18
_LINE_GAP_FACTOR = 0.5


def _validate_bbox(v: BBox) -> BBox:
    x0, y0, x1, y1 = v
    if not all(math.isfinite(c) for c in v):
        raise ValueError(f"non-finite bbox {v}")
    if x1 < x0 or y1 < y0:
        raise ValueError(f"degenerate bbox {v}")
    return v


class TextRun(StrictModel):
    page: Annotated[int, Field(ge=1)]
    bbox: BBox
    text: str
    size: float
    render_mode: int
    color: tuple[float, float, float] | None
    opacity: float

    _bbox = field_validator("bbox")(_validate_bbox)


class LinkFact(StrictModel):
    page: Annotated[int, Field(ge=1)]
    bbox: BBox
    uri: str

    _bbox = field_validator("bbox")(_validate_bbox)


class AnnotFact(StrictModel):
    page: Annotated[int, Field(ge=1)]
    bbox: BBox
    kind: str
    content: str

    _bbox = field_validator("bbox")(_validate_bbox)


class PdfFacts(StrictModel):
    num_pages: Annotated[int, Field(ge=1)]
    page_rects: list[BBox]
    metadata: dict[str, str]
    runs: list[TextRun]
    links: list[LinkFact]
    annotations: list[AnnotFact]
    image_rects: list[tuple[int, BBox]]
    filled_rects: list[tuple[int, BBox]]


def _to_bbox(rect: Sequence[float] | pymupdf.Rect | None) -> BBox | None:
    if rect is None or len(rect) != 4:
        return None
    x0, y0, x1, y1 = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
        return None
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def _to_rgb(color: Any) -> tuple[float, float, float] | None:
    if color is None or isinstance(color, (str, bytes)):
        return None
    if not isinstance(color, Sequence):
        return None
    n = len(color)
    if n == 3:
        return (float(color[0]), float(color[1]), float(color[2]))
    if n == 1:
        g = float(color[0])
        return (g, g, g)
    if n == 4:
        c, m, y, k = (float(color[0]), float(color[1]), float(color[2]), float(color[3]))
        return ((1.0 - c) * (1.0 - k), (1.0 - m) * (1.0 - k), (1.0 - y) * (1.0 - k))
    return None


def _is_near_white(rgb: tuple[float, float, float], opacity: float) -> bool:
    alpha = min(max(opacity, 0.0), 1.0)
    return all((1.0 - alpha) + alpha * channel >= _NEAR_WHITE_THRESHOLD for channel in rgb)


def _extract_runs(page: pymupdf.Page, page_number: int) -> list[TextRun]:
    runs: list[TextRun] = []
    for span in page.get_texttrace():
        chars = span.get("chars")
        if not chars:
            continue
        size = float(span.get("size", 0.0))
        direction = span.get("dir", (1.0, 0.0))
        ux, uy = float(direction[0]), float(direction[1])

        pieces: list[str] = []
        prev_origin: tuple[float, float] | None = None
        prev_bbox: BBox | None = None
        x0 = math.inf
        y0 = math.inf
        x1 = -math.inf
        y1 = -math.inf

        for char in chars:
            code = int(char[0])
            if code <= 0 or code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
                continue
            ch = chr(code)
            char_bbox = _to_bbox(char[3])
            if char_bbox is not None:
                x0 = min(x0, char_bbox[0])
                y0 = min(y0, char_bbox[1])
                x1 = max(x1, char_bbox[2])
                y1 = max(y1, char_bbox[3])

            ox, oy = float(char[2][0]), float(char[2][1])
            origin = (ox, oy) if (math.isfinite(ox) and math.isfinite(oy)) else None

            if (
                prev_origin is not None
                and prev_bbox is not None
                and origin is not None
                and char_bbox is not None
                and size > 0.0
                and not ch.isspace()
                and pieces
                and not pieces[-1].isspace()
            ):
                pox, poy = prev_origin
                perp = abs((origin[0] - pox) * (-uy) + (origin[1] - poy) * ux)
                if perp > _LINE_GAP_FACTOR * size:
                    pieces.append(" ")
                else:
                    if abs(ux) >= abs(uy):
                        gap = (
                            (char_bbox[0] - prev_bbox[2])
                            if ux >= 0
                            else (prev_bbox[0] - char_bbox[2])
                        )
                    else:
                        gap = (
                            (char_bbox[1] - prev_bbox[3])
                            if uy >= 0
                            else (prev_bbox[1] - char_bbox[3])
                        )
                    if gap > _WORD_GAP_FACTOR * size:
                        pieces.append(" ")

            pieces.append(ch)
            prev_origin = origin
            prev_bbox = char_bbox

        text = "".join(pieces)
        if not text.strip():
            continue

        bbox = _to_bbox((x0, y0, x1, y1))
        if bbox is None:
            bbox = _to_bbox(span.get("bbox"))
        if bbox is None:
            continue

        raw_opacity = span.get("opacity")
        opacity = 1.0 if raw_opacity is None else float(raw_opacity)
        runs.append(
            TextRun(
                page=page_number,
                bbox=bbox,
                text=text,
                size=size,
                render_mode=int(span.get("type", 0)),
                color=_to_rgb(span.get("color")),
                opacity=opacity,
            )
        )
    return runs


def _extract_links(page: pymupdf.Page, page_number: int) -> list[LinkFact]:
    links: list[LinkFact] = []
    for link in page.get_links():
        if link.get("kind") != pymupdf.LINK_URI:
            continue
        uri = link.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            continue
        bbox = _to_bbox(link.get("from"))
        if bbox is None:
            continue
        links.append(LinkFact(page=page_number, bbox=bbox, uri=uri))
    return links


def _extract_annotations(page: pymupdf.Page, page_number: int) -> list[AnnotFact]:
    annotations: list[AnnotFact] = []
    for annot in page.annots() or ():
        annot_type = annot.type
        kind = annot_type[1] if annot_type and len(annot_type) > 1 else str(annot_type)
        if kind in _EXCLUDED_ANNOT_KINDS:
            continue
        bbox = _to_bbox(annot.rect)
        if bbox is None:
            continue
        info = annot.info or {}
        raw_content = info.get("content")
        content = str(raw_content) if raw_content is not None else ""
        annotations.append(AnnotFact(page=page_number, bbox=bbox, kind=kind, content=content))
    return annotations


def _extract_image_rects(page: pymupdf.Page, page_number: int) -> list[tuple[int, BBox]]:
    rects: list[tuple[int, BBox]] = []
    for info in page.get_image_info():
        bbox = _to_bbox(info.get("bbox"))
        if bbox is not None:
            rects.append((page_number, bbox))
    return rects


def _extract_filled_rects(page: pymupdf.Page, page_number: int) -> list[tuple[int, BBox]]:
    rects: list[tuple[int, BBox]] = []
    for drawing in page.get_drawings():
        draw_type = drawing.get("type")
        if draw_type is not None and "f" not in draw_type:
            continue
        rgb = _to_rgb(drawing.get("fill"))
        if rgb is None:
            continue
        raw_opacity = drawing.get("fill_opacity")
        opacity = 1.0 if raw_opacity is None else float(raw_opacity)
        if _is_near_white(rgb, opacity):
            continue
        bbox = _to_bbox(drawing.get("rect"))
        if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        rects.append((page_number, bbox))
    return rects


def read_pdf_facts(path: Path) -> PdfFacts:
    """Read raw layout, text-run, link, annotation, image and fill facts from a PDF."""
    pdf_path = Path(path)
    try:
        doc = pymupdf.open(pdf_path)
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"not a readable PDF: {pdf_path} ({exc})") from exc

    with doc:
        if not doc.is_pdf:
            raise ValueError(f"not a readable PDF: {pdf_path} (not a PDF document)")
        if doc.needs_pass or doc.is_encrypted:
            raise ValueError(f"not a readable PDF: {pdf_path} (encrypted)")
        if doc.page_count == 0:
            raise ValueError(f"not a readable PDF: {pdf_path} (zero pages)")

        metadata = {
            str(k): v.strip()
            for k, v in (doc.metadata or {}).items()
            if isinstance(v, str) and v.strip()
        }

        page_rects: list[BBox] = []
        runs: list[TextRun] = []
        links: list[LinkFact] = []
        annotations: list[AnnotFact] = []
        image_rects: list[tuple[int, BBox]] = []
        filled_rects: list[tuple[int, BBox]] = []

        try:
            for page_number, page in enumerate(doc, start=1):
                page_bbox = _to_bbox(page.rect)
                if page_bbox is None:
                    raise ValueError(
                        f"not a readable PDF: {pdf_path} (invalid page rect on page {page_number})"
                    )
                page_rects.append(page_bbox)
                runs.extend(_extract_runs(page, page_number))
                links.extend(_extract_links(page, page_number))
                annotations.extend(_extract_annotations(page, page_number))
                image_rects.extend(_extract_image_rects(page, page_number))
                filled_rects.extend(_extract_filled_rects(page, page_number))
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"not a readable PDF: {pdf_path} ({exc})") from exc

        return PdfFacts(
            num_pages=doc.page_count,
            page_rects=page_rects,
            metadata=metadata,
            runs=runs,
            links=links,
            annotations=annotations,
            image_rects=image_rects,
            filled_rects=filled_rects,
        )
