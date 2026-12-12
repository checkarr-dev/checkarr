"""Layout pre-checks for ARR manuscripts."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import TYPE_CHECKING

from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.report import RULES, Finding, Location, Severity

if TYPE_CHECKING:
    from arrcheck.schemas import TextSpan

CHECK_ID = "layout.single_column_appendix"

_APPENDIX_SECTION_RE = re.compile(r"^[A-Z](?:\.\d+)*\Z")
_WIDE_SPAN_WIDTH_RATIO = 0.60
_COLUMN_MIN_RATIO = 0.30
_COLUMN_PROSE_MIN_CHARS = 400
_WIDE_PAGE_CHAR_RATIO = 0.50
_COLUMN_GUTTER_SLACK = 0.02


def _first_appendix_page(inp: CheckInput) -> int | None:
    return min(
        (
            section.start_page
            for section in inp.ms.sections
            if _APPENDIX_SECTION_RE.match(section.section_id)
        ),
        default=None,
    )


def check_appendix_columns(inp: CheckInput) -> list[Finding]:
    """Paper-level check: some appendix page must carry two-column prose."""
    appendix_start = _first_appendix_page(inp)
    if appendix_start is None:
        return [
            Finding(
                check_id=CHECK_ID,
                severity=Severity.OK,
                title="No appendix detected",
                detail=(
                    "No appendix section was detected; single-column appendix check passed."
                ),
                rule_url=RULES["cfp"],
                locations=[],
            )
        ]

    spans_by_page: dict[int, list[TextSpan]] = defaultdict(list)
    for span in inp.ms.spans:
        if span.page >= appendix_start:
            spans_by_page[span.page].append(span)

    first_column_page: int | None = None
    total_chars = 0
    wide_pages: list[int] = []
    for page in sorted(spans_by_page):
        if page < 1 or page > len(inp.facts.page_rects):
            continue
        x0, _, x1, _ = inp.facts.page_rects[page - 1]
        page_width = x1 - x0
        if page_width <= 0.0:
            continue
        middle = x0 + page_width / 2
        slack = _COLUMN_GUTTER_SLACK * page_width

        page_chars = 0
        column_chars = 0
        wide_chars = 0
        for span in spans_by_page[page]:
            chars = len(span.text.strip())
            if chars == 0:
                continue
            page_chars += chars
            width = span.bbox[2] - span.bbox[0]
            # Column text stays on one side of the page middle; rows of a centred table
            # can be column-wide but straddle it.
            in_one_half = span.bbox[2] <= middle + slack or span.bbox[0] >= middle - slack
            if width > _COLUMN_MIN_RATIO * page_width and in_one_half:
                column_chars += chars
            elif width > _WIDE_SPAN_WIDTH_RATIO * page_width:
                wide_chars += chars
        total_chars += page_chars
        if column_chars >= _COLUMN_PROSE_MIN_CHARS and first_column_page is None:
            first_column_page = page
        if page_chars > 0 and wide_chars / page_chars >= _WIDE_PAGE_CHAR_RATIO:
            wide_pages.append(page)

    if first_column_page is not None:
        return [
            Finding(
                check_id=CHECK_ID,
                severity=Severity.OK,
                title="Appendix uses two-column layout",
                detail=f"Two-column text found in the appendix, first on page {first_column_page}.",
                rule_url=RULES["cfp"],
                locations=[],
            )
        ]

    if total_chars < _COLUMN_PROSE_MIN_CHARS:
        return [
            Finding(
                check_id=CHECK_ID,
                severity=Severity.OK,
                title="Appendix too short to judge",
                detail=(
                    f"The appendix has fewer than {_COLUMN_PROSE_MIN_CHARS} characters of "
                    "text (mostly floats), so there was too little appendix text to judge "
                    "its column layout."
                ),
                rule_url=RULES["cfp"],
                locations=[],
            )
        ]

    pages = wide_pages or [appendix_start]
    listed = ", ".join(f"p. {page}" for page in wide_pages) or f"p. {appendix_start}"
    return [
        Finding(
            check_id=CHECK_ID,
            severity=Severity.CHECK,
            title="Appendix appears to be single-column",
            detail=(
                "No appendix page has two-column text. Pages where most characters are "
                f"in wide spans: {listed}. ARR requires two-column formatting throughout "
                "unless an exception applies."
            ),
            rule_url=RULES["cfp"],
            locations=[Location(page=page) for page in pages],
        )
    ]
