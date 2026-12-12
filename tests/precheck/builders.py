"""Shared synthetic builders for pre-check unit tests."""

from __future__ import annotations

from typing import Any

from arrcheck.precheck.pdf_facts import PdfFacts
from arrcheck.schemas import BBox, ParsedManuscript, Section, TextSpan

_LETTER_RECT: BBox = (0.0, 0.0, 612.0, 792.0)
_LEFT_COL_X0 = 72.0
_LEFT_COL_X1 = 290.0
_SPAN_START_Y = 72.0
_SPAN_HEIGHT = 14.0
_SPAN_STEP_Y = 20.0


def make_ms(
    sections: list[tuple[str, str, int, list[str]]],
    *,
    num_pages: int | None = None,
    paper_id: str = "synthetic",
) -> ParsedManuscript:
    """Build a synthetic ParsedManuscript from (section_id, title, start_page, texts) tuples."""
    built_sections: list[Section] = []
    spans: list[TextSpan] = []
    per_page_index: dict[int, int] = {}

    for section_id, title, start_page, texts in sections:
        span_ids: list[str] = []
        for text in texts:
            idx = per_page_index.get(start_page, 0)
            per_page_index[start_page] = idx + 1
            span_id = f"p{start_page}-b{idx}"
            y0 = _SPAN_START_Y + idx * _SPAN_STEP_Y
            bbox: BBox = (_LEFT_COL_X0, y0, _LEFT_COL_X1, y0 + _SPAN_HEIGHT)
            spans.append(
                TextSpan(
                    span_id=span_id,
                    page=start_page,
                    section_id=section_id,
                    section_title=title,
                    text=text,
                    bbox=bbox,
                    reading_order=len(spans),
                )
            )
            span_ids.append(span_id)

        level = 0 if section_id == "front" else section_id.count(".") + 1
        built_sections.append(
            Section(
                section_id=section_id,
                title=title,
                level=level,
                start_page=start_page,
                span_ids=span_ids,
            )
        )

    resolved_pages = (
        num_pages
        if num_pages is not None
        else max((start_page for _, _, start_page, _ in sections), default=1)
    )
    return ParsedManuscript(
        paper_id=paper_id,
        title="Synthetic Paper",
        num_pages=resolved_pages,
        sections=built_sections,
        spans=spans,
        source_hash="0" * 64,
    )


def make_facts(num_pages: int = 1, **fields: Any) -> PdfFacts:
    """Build a synthetic PdfFacts with letter-size page rects and empty defaults."""
    defaults: dict[str, Any] = {
        "num_pages": num_pages,
        "page_rects": [_LETTER_RECT for _ in range(num_pages)],
        "metadata": {},
        "runs": [],
        "links": [],
        "annotations": [],
        "image_rects": [],
        "filled_rects": [],
    }
    defaults.update(fields)
    return PdfFacts(**defaults)
