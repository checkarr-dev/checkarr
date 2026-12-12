from hashlib import sha256
from pathlib import Path

import pymupdf
import pytest

from arrcheck import pdf_parser


def _save(tmp_path, doc):
    path = tmp_path / "manuscript.pdf"
    doc.save(path)
    return path


def test_reading_order_uses_gutter_and_full_width_blocks(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((330, 150), "Right column first paragraph.")
        page.insert_text((50, 220), "Left column second paragraph.")
        page.insert_text((50, 150), "Left column first paragraph.")
        page.insert_text((330, 220), "Right column second paragraph.")
        page.insert_text((145, 62), "A Full-Width Manuscript Title", fontsize=22)
        page.insert_text((215, 90), "with a second line", fontsize=22)
        page.insert_text(
            (80, 330), "Table 1: This caption spans both columns and must follow the upper text."
        )
        page.insert_text((330, 365), "Right column below the table.")
        page.insert_text((50, 382), "Left column below the table.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert ms.title == "A Full-Width Manuscript Title with a second line"
    assert [s.text for s in ms.spans] == [
        "A Full-Width Manuscript Title",
        "with a second line",
        "Left column first paragraph.",
        "Left column second paragraph.",
        "Right column first paragraph.",
        "Right column second paragraph.",
        "Table 1: This caption spans both columns and must follow the upper text.",
        "Left column below the table.",
        "Right column below the table.",
    ]
    assert [s.span_id for s in ms.spans] == [f"p1-b{i}" for i in range(9)]
    assert [s.reading_order for s in ms.spans] == list(range(9))
    assert not ms.parse_warnings


def test_centered_contact_line_stays_in_front_matter(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((155, 68), "An Article with Two Columns", fontsize=22)
        page.insert_text((245, 127), "contact@example.org")
        page.insert_text((68, 200), "Abstract", fontname="hebo", fontsize=13)
        page.insert_text((310, 219), "A paragraph belongs in the right-hand column.")
        page.insert_text((310, 260), "The next paragraph stays in the right column.")
        page.insert_text((68, 220), "The abstract starts on this side of the page.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [(s.text, s.section_id) for s in ms.spans[:3]] == [
        ("An Article with Two Columns", "front"),
        ("contact@example.org", "front"),
        ("Abstract", "abstract"),
    ]
    assert not ms.parse_warnings


def test_short_centered_table_caption_stays_between_column_groups(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((310, 119), "A right-column paragraph above the table.")
        page.insert_text((68, 157), "A left-column paragraph above the table.")
        page.insert_text((260, 220), "Table 1: Scores.")
        page.insert_text((310, 300), "A right-column paragraph below the table.")
        page.insert_text((68, 325), "A left-column paragraph below the table.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [s.text for s in ms.spans] == [
        "A left-column paragraph above the table.",
        "A right-column paragraph above the table.",
        "Table 1: Scores.",
        "A left-column paragraph below the table.",
        "A right-column paragraph below the table.",
    ]
    assert not ms.parse_warnings


def test_straddling_block_warns_without_dropping_text(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((60, 130), "A long paragraph establishes the left column.")
        page.insert_text((280, 240), "Overlapping text")
        page.insert_text((320, 138), "A similar paragraph establishes the right column.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert any("page 1: ambiguous column layout" in warning for warning in ms.parse_warnings)
    assert any(s.text == "Overlapping text" for s in ms.spans)


def test_warns_when_extractor_fuses_columns_into_one_block(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((60, 130), "A long paragraph establishes the left column.")
        page.insert_text((320, 130), "A similar paragraph establishes the right column.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert "page 1: ambiguous column layout" in ms.parse_warnings
    assert [span.text for span in ms.spans] == [
        "A long paragraph establishes the left column. A similar paragraph establishes the right column.",
    ]


def test_numbered_and_appendix_headings_assign_sections(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        for y, heading in (
            (90, "Abstract"),
            (160, "1. Introduction"),
            (220, "1.2 Datasets"),
            (300, "Limitations"),
            (370, "References"),
            (450, "A Appendix"),
            (510, "A.1 Supplemental Data"),
            (570, "A.1.1 Training Setup"),
            (670, "Limitations"),
        ):
            page.insert_text((72, y), heading, fontname="hebo", fontsize=13)
        page.insert_text((72, 55), "Article title", fontsize=19)
        page.insert_text((72, 246), "2. Data listed in a paragraph, not a section heading.")
        page.insert_text((72, 610), "Settings and seeds were recorded.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [(s.section_id, s.level) for s in ms.sections] == [
        ("front", 0), ("abstract", 1), ("1", 1), ("1.2", 2),
        ("limitations", 1), ("references", 1), ("A", 1), ("A.1", 2),
        ("A.1.1", 3), ("limitations-2", 1),
    ]
    by_section = {s.section_id: s for s in ms.sections}
    by_span = {s.span_id: s for s in ms.spans}
    assert by_section["1.2"].warnings
    assert [by_span[s].text for s in by_section["1.2"].span_ids] == [
        "1.2 Datasets", "2. Data listed in a paragraph, not a section heading.",
    ]
    assert by_span[by_section["A.1.1"].span_ids[-1]].section_title == "Training Setup"


def test_same_baseline_heading_fragments_and_wrapped_title(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 80), "A.1.1", fontname="hebo")
        page.insert_text((112, 80), "Settings Used in the", fontname="hebo")
        page.insert_text((112, 93), "Experiments", fontname="hebo")
        page.insert_text((72, 107), "The training run used three seeds.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    section = next(s for s in ms.sections if s.section_id == "A.1.1")
    by_span = {s.span_id: s for s in ms.spans}
    assert section.title == "Settings Used in the Experiments"
    assert [by_span[s].text for s in section.span_ids] == [
        "A.1.1 Settings Used in the Experiments The training run used three seeds.",
    ]


def test_affiliation_and_figure_labels_do_not_create_sections(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((190, 78), "A Manuscript Title", fontsize=20)
        page.insert_text((166, 128), "1 Department of Engineering, Northern University", fontsize=13)
        page.insert_text((72, 220), "Abstract", fontname="hebo", fontsize=13)
        page.insert_text((72, 270), "1 Introduction", fontname="hebo", fontsize=13)
        page.draw_rect(pymupdf.Rect(66, 305, 420, 427))
        page.insert_text((80, 340), "2 Diagram Label", fontname="hebo", fontsize=13)
        page.insert_text((86, 387), "3. Another Diagram Label", fontname="hebo", fontsize=7)
        page.insert_text((72, 450), "2 Methodology", fontname="hebo", fontsize=13)
        page.insert_text((72, 490), "The method used a single training pass.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [(s.section_id, s.title) for s in ms.sections] == [
        ("front", "Front Matter"), ("abstract", "Abstract"),
        ("1", "Introduction"), ("2", "Methodology"),
    ]
    assert next(s for s in ms.spans if "Department" in s.text).section_id == "front"
    assert next(s for s in ms.spans if s.text == "2 Diagram Label").section_id == "1"


def test_mixed_bold_and_math_subsection(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 85), "3 Experiments", fontname="hebo", fontsize=13)
        page.insert_text((72, 155), "3.3 Ablation Study", fontname="hebo", fontsize=12)
        page.insert_text((72, 225), "3.3.2 Impact of top-", fontname="hebo", fontsize=11)
        x = 72 + pymupdf.get_text_length("3.3.2 Impact of top-", fontname="hebo", fontsize=11)
        page.insert_text((x, 225), "k", fontname="heit", fontsize=11)
        page.insert_text((72, 280), "The experiment varied this parameter.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert ms.spans[-1].section_id == "3.3.2"
    assert ms.spans[-1].section_title == "Impact of top-k"


def test_unnumbered_headings_match_body_heading_style(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 85), "Article title", fontsize=20)
        page.insert_text((72, 155), "Limitations", fontname="hebo", fontsize=13)
        page.insert_text((72, 225), "Ethics", fontname="hebo", fontsize=13)
        page.insert_text((72, 265), "Participants gave informed consent.")
        page.insert_text((72, 310), "Bold Inline Label", fontname="hebo", fontsize=11)
        page.insert_text((72, 350), "This is still part of the ethics section.")
        page.insert_text((72, 405), "Policy for Data Sharing", fontname="hebo", fontsize=13)
        page.insert_text((72, 440), "Participants could withdraw recordings.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [s.section_id for s in ms.sections] == [
        "front", "limitations", "ethics", "policy-for-data-sharing",
    ]
    assert ms.spans[-3].section_id == "ethics"
    assert ms.spans[-1].section_id == "policy-for-data-sharing"


def test_unnumbered_heading_with_ampersand(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 85), "Article title", fontsize=20)
        page.insert_text((72, 155), "Conclusion", fontname="hebo", fontsize=13)
        page.insert_text((72, 185), "The method works.")
        page.insert_text((72, 225), "Limitations & Potential Risks", fontname="hebo", fontsize=13)
        page.insert_text((72, 265), "The study covers English only.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert ms.sections[-1].title == "Limitations & Potential Risks"
    assert ms.spans[-1].section_id == ms.sections[-1].section_id


def test_body_size_ignores_small_print_appendix(tmp_path):
    # Long 7pt appendices must not make 11pt body lines look like headings.
    body = "The method decomposes each check into small explicit criteria for review."
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 60), "1 Introduction", fontname="hebo", fontsize=12)
        page.insert_text((72, 80), "\n".join([body] * 8), fontsize=11)
        page.insert_text((72, 240), "2 Method", fontname="hebo", fontsize=12)
        page.insert_text((72, 265), "\n".join(
            ["A rubric verifies a candidate patch by decomposing it", *[body] * 6]), fontsize=11)
        page.insert_text((72, 420), "3", fontname="hebo", fontsize=12)
        page.insert_text((90, 420), "Limitations", fontname="hebo", fontsize=12)
        page.insert_text((72, 445), "\n".join([body] * 4), fontsize=11)
        page = doc.new_page()
        page.insert_text((72, 60), "References", fontname="hebo", fontsize=12)
        page.insert_text((72, 80), "\n".join(["A. Author. 2025. A cited paper."] * 10), fontsize=10)
        for _ in range(3):
            page = doc.new_page()
            page.insert_text((72, 40), "\n".join([body * 2] * 90), fontsize=7)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [(s.section_id, s.title) for s in ms.sections] == [
        ("1", "Introduction"), ("2", "Method"), ("3", "Limitations"), ("references", "References"),
    ]


def test_rejects_duplicate_and_backwards_numbers_without_reopening_sections(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        for y, heading in (
            (120, "1 Introduction"), (180, "1.2 Overview"), (240, "1.1 Earlier"),
            (300, "2 Methodology"), (360, "1 Repeated"), (420, "1.3 Earlier Parent"),
            (480, "3 Results"),
        ):
            page.insert_text((72, y), heading, fontname="hebo", fontsize=13)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [s.section_id for s in ms.sections] == ["1", "1.2", "2", "3"]
    assert [s.section_id for s in ms.spans] == ["1", "1.2", "1.2", "2", "2", "2", "3"]
    assert any("1.1" in w for w in ms.sections[1].warnings)
    assert any("duplicate" in w for w in ms.sections[2].warnings)
    assert any("1.3" in w for w in ms.sections[2].warnings)


def test_exact_bbox_coordinates_for_rotated_page(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=360, height=640)
        position = pymupdf.Point(170, 490)
        page.insert_text(position, "Body text in unrotated coordinates.")
        expected_bbox = pymupdf.Rect(page.get_text("dict")["blocks"][0]["bbox"])
        bounds = page.rect
        page.set_rotation(90)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    span = ms.spans[0]
    assert span.page == 1
    assert any("page 1" in w and "rotat" in w for w in ms.parse_warnings)
    assert pymupdf.Rect(span.bbox) == expected_bbox
    assert pymupdf.Rect(span.bbox).contains(position)
    assert bounds.contains(pymupdf.Rect(span.bbox))
    assert ms.source_hash == sha256(path.read_bytes()).hexdigest()


def test_dehyphenates_letter_continuations_only(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 85), "A multi-\nline paragraph with a score of 1-\n5 after wrapping.")
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [s.text for s in ms.spans] == ["A multiline paragraph with a score of 1- 5 after wrapping."]


def test_records_dropped_hyphens_and_joins_after_a_hanging_indent():
    def line(text, x, baseline):
        return pdf_parser._Line(text, x, baseline, 10.0, "Times", 0, len(text), True)

    text, joins = pdf_parser._join_lines([
        line("Ann Lee. 2019. Decou-", 72.0, 85.0),
        line("pled weight decay by weakly-", 83.0, 97.0),
        line("supervised training.", 83.0, 109.0),
    ])
    assert text == "Ann Lee. 2019. Decoupled weight decay by weaklysupervised training."
    assert joins == (len("Ann Lee. 2019. Decou"), len("Ann Lee. 2019. Decoupled weight decay by weakly"))


@pytest.mark.parametrize(
    ("first", "second", "joined"),
    [
        ("See https://ast-", "astrec.nict.go.jp/en/ for", "See https://ast-astrec.nict.go.jp/en/ for"),
        (
            "Code: https://github.com/jdoe/detect-",
            "pretrain-code-contamination.",
            "Code: https://github.com/jdoe/detect-pretrain-code-contamination.",
        ),
        ("At www.foo-", "bar.org today.", "At www.foo-bar.org today."),
    ],
)
def test_keeps_line_end_hyphens_inside_links(first, second, joined):
    def line(text, baseline):
        return pdf_parser._Line(text, 72.0, baseline, 10.0, "Times", 0, len(text), True)

    assert pdf_parser._join_lines([line(first, 85.0), line(second, 97.0)]) == (joined, ())


def test_drops_repeated_marginalia_but_preserves_footnotes(tmp_path):
    with pymupdf.open() as doc:
        for number in (1, 2):
            page = doc.new_page(width=600, height=800)
            page.insert_text((60, 36), "Running header")
            page.insert_text((60, 777), "Proceedings footer")
            page.insert_text((295, 786), str(number))
            page.insert_text((65, 720), f"Footnote {number} provides a citation.", fontsize=8)
            page.insert_text((65, 200), f"Body on page {number}.")
            for y, line_number in ((200, 101), (218, 102), (236, 103)):
                page.insert_text((25, y), str(line_number), fontsize=8)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [(s.page, s.span_id, s.reading_order, s.text) for s in ms.spans] == [
        (1, "p1-b0", 0, "Body on page 1."),
        (1, "p1-b1", 1, "Footnote 1 provides a citation."),
        (2, "p2-b0", 2, "Body on page 2."),
        (2, "p2-b1", 3, "Footnote 2 provides a citation."),
    ]


_RULER = Path(__file__).parent / "fixtures" / "review_ruler"
_MARGIN_NOTES = ["TODO: cite the station report", "TODO: add the template to the appendix"]


def test_review_ruler_parses_like_the_same_pages_without_it():
    # ruler.pdf and plain.pdf come from one source (fixtures/review_ruler/ruler.tex);
    # only plain.pdf leaves out the line numbers and the margin notes.
    ruler = pdf_parser.parse_manuscript(_RULER / "ruler.pdf", "ruler")
    plain = pdf_parser.parse_manuscript(_RULER / "plain.pdf", "plain")
    body = [s for s in ruler.spans if s.text not in _MARGIN_NOTES]
    assert [(s.page, s.section_id, s.text) for s in body] == [
        (s.page, s.section_id, s.text) for s in plain.spans
    ]
    for got, want in zip(body, plain.spans):
        assert got.bbox == pytest.approx(want.bbox, abs=0.5), got.text
    assert [(s.section_id, s.title) for s in ruler.sections] == [
        (s.section_id, s.title) for s in plain.sections
    ]
    assert ruler.parse_warnings == plain.parse_warnings


def test_margin_notes_printed_over_the_ruler_stay_whole():
    ruler = pdf_parser.parse_manuscript(_RULER / "ruler.pdf", "ruler")
    assert [s.text for s in ruler.spans if "TODO" in s.text] == _MARGIN_NOTES


def test_drops_short_ruler_runs_once_the_document_has_a_ruler(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        for i in range(6):
            page.insert_text((71, 120 + 14 * i), f"First page line {i + 1}.")
            page.insert_text((12, 120 + 14 * i), f"{i + 1:03d}", fontsize=7)
        page = doc.new_page(width=595, height=842)
        for i in range(2):
            page.insert_text((71, 120 + 14 * i), f"Second page line {i + 1}.")
            page.insert_text((12, 120 + 14 * i), f"{i + 7:03d}", fontsize=7)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [" ".join(s.text for s in ms.spans if s.page == page) for page in (1, 2)] == [
        " ".join(f"First page line {i}." for i in range(1, 7)),
        "Second page line 1. Second page line 2.",
    ]


def _ruler(page, rows, start, *, left=True, right=False):
    # lineno-style numbers beside each listed row (y = 120 + 14 * row).
    for i, row in enumerate(rows):
        y = 120 + 14 * row
        if left:
            page.insert_text((12, y), f"{start + i:03d}", fontsize=7)
        if right:
            page.insert_text((566, y), f"{start + 500 + i:03d}", fontsize=7)


def _words(ms):
    return " ".join(s.text for s in ms.spans).split()


def test_unaligned_margin_numbers_are_not_a_ruler(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        for i, x in enumerate((8, 34, 20)):
            page.insert_text((x, 120 + 14 * i), str(i + 1), fontsize=7 + i)
        page.insert_text((71, 300), "Body text.")
        path = _save(tmp_path, doc)

    assert _words(pdf_parser.parse_manuscript(path, "fixture")) == ["1", "2", "3", "Body", "text."]


def test_ruler_is_not_applied_to_pages_of_another_width(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        for row in range(6):
            page.insert_text((71, 120 + 14 * row), f"Portrait line {row + 1}.")
        _ruler(page, range(6), 1, left=False, right=True)
        page = doc.new_page(width=842, height=595)
        page.insert_text((71, 120), "Landscape table:")
        page.insert_text((567, 120), "128", fontsize=7)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert "128" in [w for s in ms.spans if s.page == 2 for w in s.text.split()]


def test_float_row_reaching_into_the_ruler_stays_in_its_block(tmp_path):
    wide = "Wide row " + "x" * 86
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        page.insert_text((71, 120), "Row above.")
        page.insert_text((71, 134), wide)
        page.insert_text((71, 148), "Row below.")
        _ruler(page, range(5, 11), 1, left=False, right=True)
        for row in range(5, 11):
            page.insert_text((71, 120 + 14 * row), f"Body line {row}.")
        path = _save(tmp_path, doc)

    assert pymupdf.open(path)[0].search_for(wide)[0].x1 > 570
    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [s.text for s in ms.spans][0] == f"Row above. {wide} Row below."


def test_margin_notes_on_both_sides_of_one_row_stay_apart(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        for row in range(6):
            page.insert_text((71, 120 + 14 * row), f"Left line {row + 1}.")
            page.insert_text((306, 120 + 14 * row), f"Right line {row + 1}.")
        _ruler(page, range(6), 1, right=True)
        page.insert_text((2, 148), "TODO: left", fontsize=8)
        page.insert_text((540, 148), "TODO: right", fontsize=8)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert sorted(s.text for s in ms.spans if "TODO" in s.text) == ["TODO: left", "TODO: right"]


def test_hanging_number_beside_a_note_is_not_part_of_it(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        for row in range(6):
            page.insert_text((71, 120 + 14 * row), f"Code line {row + 1}.")
        _ruler(page, range(6), 1)
        page.insert_text((2, 148), "TODO", fontsize=8)
        page.insert_text((60, 148), "3", fontsize=8)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [s.text for s in ms.spans if "TODO" in s.text] == ["TODO"]


def test_drops_wider_ruler_numbers_in_a_short_run(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        for row in range(6):
            page.insert_text((71, 120 + 14 * row), f"First page line {row + 1}.")
        _ruler(page, range(6), 994)
        page = doc.new_page(width=595, height=842)
        for row in range(2):
            page.insert_text((71, 120 + 14 * row), f"Second page line {row + 1}.")
            page.insert_text((8, 120 + 14 * row), str(1000 + row), fontsize=7)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [s.text for s in ms.spans if s.page == 2] == ["Second page line 1. Second page line 2."]


def test_vertical_text_over_the_ruler_is_kept_once(tmp_path):
    label = "Accuracy of the model"
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        for row in range(6):
            page.insert_text((71, 120 + 14 * row), f"Body line {row + 1}.")
        _ruler(page, range(6), 1)
        page.insert_text((20, 220), label, fontsize=9, rotate=90)
        path = _save(tmp_path, doc)

    ms = pdf_parser.parse_manuscript(path, "fixture")
    assert [s.text for s in ms.spans if s.text not in {f"Body line {r}." for r in range(1, 7)}
            and not s.text.startswith("Body line")] == [label]
