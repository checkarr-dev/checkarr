"""Tests for the single-column appendix layout pre-check."""

from __future__ import annotations

from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.checks.layout import check_appendix_columns
from arrcheck.precheck.form import load_form
from arrcheck.precheck.pdf_facts import PdfFacts
from arrcheck.precheck.report import RULES, Location, Severity
from arrcheck.schemas import BBox, ParsedManuscript, TextSpan

from tests.precheck.builders import make_facts, make_ms

_FORM = load_form("arr-2026")
_LEFT_COL: BBox = (72.0, 100.0, 290.0, 114.0)  # width 218 / 612 = 35.6%
_RIGHT_COL: BBox = (322.0, 100.0, 540.0, 114.0)  # width 218 / 612 = 35.6%
_WIDE_BOX: BBox = (72.0, 100.0, 540.0, 114.0)  # width 468 / 612 = 76.5%


def _make_input(ms: ParsedManuscript, facts: PdfFacts) -> CheckInput:
    return CheckInput(
        ms=ms,
        facts=facts,
        declarations=None,
        form=_FORM,
        page_limit=8,
        authors=[],
    )


def _with_span_specs(
    ms: ParsedManuscript,
    specs: list[tuple[int, str, str, BBox, str]],
) -> ParsedManuscript:
    """Replace spans on ``ms`` with explicit (page, section_id, title, bbox, text) entries."""
    spans = [
        TextSpan(
            span_id=f"p{page}-s{idx}",
            page=page,
            section_id=section_id,
            section_title=title,
            text=text,
            bbox=bbox,
            reading_order=idx,
        )
        for idx, (page, section_id, title, bbox, text) in enumerate(specs)
    ]
    return ms.model_copy(update={"spans": spans})


def test_two_column_appendix_ok() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Title"]),
            ("1", "Introduction", 1, ["Body text."]),
            ("references", "References", 9, ["Ref 1."]),
            (
                "A",
                "Appendix Details",
                10,
                ["Left column paragraph.", "Right column paragraph."],
            ),
        ],
        num_pages=10,
    )
    ms = _with_span_specs(
        ms,
        [
            (1, "1", "Introduction", _LEFT_COL, "Body text."),
            (9, "references", "References", _LEFT_COL, "Ref 1."),
            (10, "A", "Appendix Details", _LEFT_COL, "A" * 200),
            (10, "A", "Appendix Details", _RIGHT_COL, "B" * 200),
        ],
    )
    findings = check_appendix_columns(_make_input(ms, make_facts(10)))
    assert len(findings) == 1
    assert findings[0].check_id == "layout.single_column_appendix"
    assert findings[0].severity is Severity.OK
    assert findings[0].locations == []


def _prose_ms(
    specs: list[tuple[int, BBox, str]], num_pages: int = 12
) -> ParsedManuscript:
    ms = make_ms(
        [("1", "Introduction", 1, ["Body."]), ("A", "Appendix", 10, ["x"])],
        num_pages=num_pages,
    )
    return _with_span_specs(
        ms, [(page, "A", "Appendix", bbox, text) for page, bbox, text in specs]
    )


def test_onecolumn_appendix_is_check_with_locations() -> None:
    ms = _prose_ms([(10, _WIDE_BOX, "W" * 600), (11, _WIDE_BOX, "V" * 600)])
    findings = check_appendix_columns(_make_input(ms, make_facts(12)))
    assert len(findings) == 1
    finding = findings[0]
    assert finding.check_id == "layout.single_column_appendix"
    assert finding.severity is Severity.CHECK
    assert finding.title == "Appendix appears to be single-column"
    assert "unless an exception applies" in finding.detail
    assert finding.rule_url == RULES["cfp"]
    assert finding.locations == [Location(page=10), Location(page=11)]


def test_two_column_appendix_with_full_width_table_page_ok() -> None:
    ms = _prose_ms(
        [
            (10, _WIDE_BOX, "T" * 900),
            (11, _LEFT_COL, "L" * 250),
            (11, _RIGHT_COL, "R" * 250),
        ]
    )
    findings = check_appendix_columns(_make_input(ms, make_facts(12)))
    assert len(findings) == 1
    assert findings[0].severity is Severity.OK
    assert findings[0].title == "Appendix uses two-column layout"
    assert "page 11" in findings[0].detail


def test_only_small_full_width_float_text_is_ok_too_little() -> None:
    ms = _prose_ms([(10, _WIDE_BOX, "F" * 399)])
    findings = check_appendix_columns(_make_input(ms, make_facts(12)))
    assert findings[0].severity is Severity.OK
    assert "too little" in findings[0].detail


def test_column_prose_399_vs_400_chars() -> None:
    low = check_appendix_columns(
        _make_input(_prose_ms([(10, _LEFT_COL, "a" * 399)]), make_facts(12))
    )
    assert low[0].severity is Severity.OK  # too little text overall
    low_mixed = check_appendix_columns(
        _make_input(
            _prose_ms([(10, _LEFT_COL, "a" * 399), (10, _WIDE_BOX, "w" * 100)]),
            make_facts(12),
        )
    )
    assert low_mixed[0].severity is Severity.CHECK
    at = check_appendix_columns(
        _make_input(_prose_ms([(10, _LEFT_COL, "a" * 400)]), make_facts(12))
    )
    assert at[0].severity is Severity.OK
    assert at[0].title == "Appendix uses two-column layout"


def test_column_line_width_bounds() -> None:
    # 30% of 612 = 183.6 is excluded; a wider line inside one page half is column text.
    narrow: BBox = (50.0, 100.0, 50.0 + 183.6, 114.0)
    filler = (10, _WIDE_BOX, "w" * 500)
    res = check_appendix_columns(
        _make_input(_prose_ms([(10, narrow, "n" * 500), filler]), make_facts(12))
    )
    assert res[0].severity is Severity.CHECK
    res = check_appendix_columns(
        _make_input(_prose_ms([(10, _LEFT_COL, "n" * 500), filler]), make_facts(12))
    )
    assert res[0].severity is Severity.OK


def test_centred_table_rows_are_not_column_text() -> None:
    # Rows of a centred full-width table: column-wide (53%) but across the page middle.
    row: BBox = (177.0, 100.0, 502.0, 114.0)
    ms = _prose_ms([(10, row, "Vision-Only 54.4 53.0 54.5 " * 20), (10, _WIDE_BOX, "w" * 600)])
    findings = check_appendix_columns(_make_input(ms, make_facts(12)))
    assert findings[0].severity is Severity.CHECK


def test_no_appendix_ok() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Title"]),
            ("1", "Introduction", 1, ["Intro text."]),
            ("limitations", "Limitations", 8, ["Limitations text."]),
            ("references", "References", 9, ["Ref 1."]),
        ],
        num_pages=9,
    )
    findings = check_appendix_columns(_make_input(ms, make_facts(9)))
    assert len(findings) == 1
    assert findings[0].check_id == "layout.single_column_appendix"
    assert findings[0].severity is Severity.OK
    assert findings[0].locations == []


def test_check_lists_only_wide_pages() -> None:
    ms = _prose_ms(
        [
            (10, _WIDE_BOX, "W" * 500),
            (11, narrow_box := (72.0, 100.0, 150.0, 114.0), "n" * 500),
            (12, _WIDE_BOX, "W" * 500),
        ]
    )
    assert narrow_box
    findings = check_appendix_columns(_make_input(ms, make_facts(12)))
    assert findings[0].severity is Severity.CHECK
    assert findings[0].locations == [Location(page=10), Location(page=12)]


def test_subsection_appendix_id_and_offset_page_rect() -> None:
    ms = make_ms([("A.1", "Appendix Subsection", 3, ["x"])], num_pages=3)
    # Page rect shifted by +20pt on x-axis, still width 600.0; 60% = 360.0, 30% = 180.0.
    facts = make_facts(3, page_rects=[(20.0, 0.0, 620.0, 792.0) for _ in range(3)])
    column: BBox = (40.0, 100.0, 300.0, 114.0)  # left of the middle (320): a column line
    ms = _with_span_specs(ms, [(3, "A.1", "Appendix Subsection", column, "C" * 400)])
    findings = check_appendix_columns(_make_input(ms, facts))
    assert findings[0].severity is Severity.OK
    wide: BBox = (40.0, 100.0, 420.0, 114.0)  # width 380 > 360
    ms = _with_span_specs(ms, [(3, "A.1", "Appendix Subsection", wide, "W" * 400)])
    findings = check_appendix_columns(_make_input(ms, facts))
    assert findings[0].severity is Severity.CHECK
    assert findings[0].locations == [Location(page=3)]
