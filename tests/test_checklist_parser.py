"""Tests for the checklist parser.

Real behaviour is pinned on the two committed ACL 2026 checklist PDFs; edge
cases use synthetic PDFs drawn with the same encoding (a ``□`` glyph with a
``✓``/``✗``/tiny ``N/A`` glyph on top, upright question, italic response).
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from arrcheck.checklist_parser import (
    ChecklistEntry,
    Glyph,
    build_entries,
    find_section_refs,
    normalize_section_refs,
    read_entries,
)
from arrcheck.schemas import Answer

FIXTURES = Path(__file__).parent / "fixtures"
SHAPE = FIXTURES / "2026.acl-long.529.checklist.pdf"
RECOQA = FIXTURES / "2026.acl-long.1242.checklist.pdf"

VERSION = "ARR Responsible NLP Checklist (ACL 2026 subset)"
ITEM_IDS = ["A1", "B6", "C2", "C3", "D", "D1", "D2"]
ALL_LABELS = "A A1 A2 B B4 B6 C C2 C3 D D1 D2 D3 D4 E E1".split()

QUESTIONS = {
    "A1": "Did you describe the limitations of your work?",
    "B6": (
        "Did you report relevant statistics like the number of examples, details of "
        "train/test/dev splits, etc. for the data that you used/created?"
    ),
    "C2": (
        "Did you discuss the experimental setup, including hyperparameter search and "
        "best-found hyperparameter values?"
    ),
    "C3": (
        "Did you report descriptive statistics about your results (e.g., error bars around "
        "results, summary statistics from sets of experiments), and is it transparent whether "
        "you are reporting the max, mean, etc. or just a single run?"
    ),
    "D": "Did you use human annotators (e.g., crowdworkers) or research with human subjects?",
    "D1": (
        "Did you report the full text of instructions given to participants, including e.g., "
        "screenshots, disclaimers of any risks to participants or annotators, etc.?"
    ),
    "D2": (
        "Did you report information about how you recruited (e.g., crowdsourcing platform, "
        "students) and paid participants, and discuss if such payment is adequate given the "
        "participants’ demographic (e.g., country of residence)?"
    ),
}


def _entries(pdf: Path) -> dict[str, ChecklistEntry]:
    return {entry.label: entry for entry in read_entries(pdf)[0]}


# --------------------------------------------------------------------------
# Committed fixtures
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pdf", "answers"),
    [
        (SHAPE, ["Yes", "Yes", "Yes", "Yes", "Yes", "NA", "NA"]),
        (RECOQA, ["Yes", "Yes", "Yes", "No", "Yes", "Yes", "No"]),
    ],
    ids=["shape-529", "recoqa-1242"],
)
def test_fixture_answers(pdf: Path, answers: list[str]) -> None:
    entries, _, version, warnings = read_entries(pdf)
    by_label = {e.label: e for e in entries}
    assert [by_label[label].answer.value for label in ITEM_IDS] == answers
    assert all(e.warnings == () for e in entries)
    assert (version, warnings) == (VERSION, [])


@pytest.mark.parametrize("pdf", [SHAPE, RECOQA], ids=["shape-529", "recoqa-1242"])
def test_fixture_questions_are_joined_across_lines(pdf: Path) -> None:
    entries = _entries(pdf)
    assert {label: entries[label].question_text for label in QUESTIONS} == QUESTIONS


def test_shape_responses_and_section_refs() -> None:
    entries = _entries(SHAPE)
    got = {
        label: (entries[label].response, normalize_section_refs(entries[label].response or ""))
        for label in ITEM_IDS
    }
    assert got == {
        "A1": ("This paper has a Limitations section.", ["limitations"]),
        "B6": ("A.1 & A.2", ["A.1", "A.2"]),
        "C2": ("A.6.1", ["A.6.1"]),
        "C3": ("A.6.1", ["A.6.1"]),
        "D": (None, []),
        "D1": (None, []),
        "D2": (None, []),
    }


def test_left_blank_becomes_none_but_stays_in_raw_text() -> None:
    d1 = _entries(SHAPE)["D1"]
    assert d1.response is None
    assert d1.raw_text == (
        "□N/A D1. Did you report the full text of instructions given to participants, "
        "including e.g., screenshots,\n"
        "disclaimers of any risks to participants or annotators, etc.?\n"
        "(left blank)"
    )


def test_recoqa_multiline_responses() -> None:
    items = _entries(RECOQA)
    assert items["B6"].response == (
        "Section 3.5 (Data Annotation and Verification), and Appendix D (Statistics)"
    )
    assert normalize_section_refs(items["B6"].response) == ["3.5", "D"]
    assert normalize_section_refs(items["C2"].response) == ["5.1", "F"]
    assert items["C3"].response == (
        "Due to the high resource and time consumption of calling LLMs, the experimental "
        "results in this paper are based on single run results."
    )
    assert normalize_section_refs(items["C3"].response) == []
    # Two response lines; the second is the last text line above the footnote.
    assert items["D1"].response == (
        "Section 3.1 (Data Collection and Preprocessing), Section 3.3 (QA Pair Generation), "
        "and Appendix B (QA Pairs Evaluation)"
    )
    assert normalize_section_refs(items["D1"].response) == ["3.1", "3.3", "B"]
    # D2 starts the second page: three question lines, four response lines.
    assert items["D2"].response == (
        "In this experiment, we sought student volunteers through online recruitment. All "
        "participants were informed before the experiment that the project was a voluntary "
        "service, and they participated on a voluntary basis. For real estate experts and "
        "salespeople, we communicated with them through online consultation, and we did not "
        "pay any compensation to these participants"
    )
    assert items["D2"].raw_text.count("\n") == 6


@pytest.mark.parametrize("pdf", [SHAPE, RECOQA], ids=["shape-529", "recoqa-1242"])
def test_fixture_legend_and_footnote_are_excluded(pdf: Path) -> None:
    entries, unlabelled, version, warnings = read_entries(pdf)
    # 16 labelled boxes; the 4 legend boxes are neither entries nor strays.
    assert [e.label for e in entries] == ALL_LABELS
    assert unlabelled == 0
    assert (version, warnings) == (VERSION, [])
    text = "\n".join(e.raw_text for e in entries)
    assert "the authors" not in text
    assert "Rolling Review" not in text
    assert "subset of ARR" not in text


def test_fixture_every_answer() -> None:
    entries, *_ = read_entries(RECOQA)
    assert {e.label: e.answer.value for e in entries} == {
        "A": "Yes",
        "A1": "Yes",
        "A2": "NA",
        "B": "Yes",
        "B4": "No",
        "B6": "Yes",
        "C": "Yes",
        "C2": "Yes",
        "C3": "No",
        "D": "Yes",
        "D1": "Yes",
        "D2": "No",
        "D3": "No",
        "D4": "NA",
        "E": "Yes",
        "E1": "Yes",
    }


# --------------------------------------------------------------------------
# Synthetic checklist PDFs
# --------------------------------------------------------------------------

YES, NO, NA = "✓", "✗", "N/A"
BOX_X, TEXT_X, PITCH = 78.0, 92.0, 13.5
FOOTER = "ACL 2026 used a subset of ARR checklist form."


class Sheet:
    """One page of a synthetic checklist drawn with the published glyph encoding."""

    def __init__(self, doc: pymupdf.Document) -> None:
        self.page = doc.new_page()
        self.writer = pymupdf.TextWriter(self.page.rect)
        self.box_font = pymupdf.Font("cjk")
        self.mark_font = pymupdf.Font("zadb")
        self.upright = pymupdf.Font("tiro")
        self.italic = pymupdf.Font("tiit")
        self.y = 90.0

    def box(self, marks: tuple[str, ...], x: float = BOX_X) -> None:
        self.writer.append((x, self.y), "□", font=self.box_font, fontsize=14)
        # Each further mark is nudged right: glyphs stacked at the very same
        # spot are one glyph to a PDF text extractor.
        for k, mark in enumerate(marks):
            if mark == NA:
                self.writer.append((x + 1, self.y - 3), NA, font=self.upright, fontsize=5)
            else:
                origin = (x + 1 + k, self.y - 2)
                self.writer.append(origin, mark, font=self.mark_font, fontsize=14)

    def text(self, text: str, *, italic: bool = False, x: float = TEXT_X, size: float = 11) -> None:
        font = self.italic if italic else self.upright
        self.writer.append((x, self.y), text, font=font, fontsize=size)
        self.y += PITCH

    def item(
        self,
        label: str,
        marks: tuple[str, ...],
        question: tuple[str, ...] = ("Did you do it?",),
        response: tuple[str, ...] = ("(left blank)",),
    ) -> None:
        self.box(marks)
        self.text(f"{label}. {question[0]}")
        for line in question[1:]:
            self.text(line)
        for line in response:
            self.text(line, italic=True)
        self.y += 4

    def header(self, label: str, marks: tuple[str, ...] = (YES,)) -> None:
        self.item(label, marks, ("Did you use this section?",), ())

    def footnote(self, text: str = FOOTER) -> None:
        self.y = 752.0
        self.page.draw_line((71, self.y), (131, self.y))
        self.y += 10
        self.text(text, x=71, size=9)

    def finish(self) -> None:
        self.writer.write_text(self.page)


def make_checklist(
    path: Path,
    overrides: dict[str, dict] | None = None,
    *,
    omit: tuple[str, ...] = (),
    footer: bool = True,
) -> Path:
    """A one-page checklist with every item ticked ``✓`` unless overridden."""
    overrides = overrides or {}
    doc = pymupdf.open()
    sheet = Sheet(doc)
    sheet.text("Responsible NLP Checklist", x=71, size=12)
    sheet.y += 10
    for label in ("A", "A1", "B", "B6", "C", "C2", "C3", "D", "D1", "D2"):
        if label in omit:
            continue
        spec = overrides.get(label, {})
        if len(label) == 1:
            sheet.header(label, spec.get("marks", (YES,)))
        else:
            sheet.item(
                label, spec.get("marks", (YES,)), **{k: spec[k] for k in spec if k != "marks"}
            )
    if footer:
        sheet.footnote()
    sheet.finish()
    doc.save(path)
    doc.close()
    return path


def test_synthetic_all_mark_kinds(tmp_path: Path) -> None:
    pdf = make_checklist(
        tmp_path / "c.pdf",
        {
            "A1": {"response": ("This paper has a Limitations section.",)},
            "B6": {"marks": (NO,), "response": ("We reuse an existing dataset,", "see Sec. 3.")},
            "C2": {
                "question": ("Did you discuss the experimental", "setup in full?"),
                "response": ("4.1 and F",),
            },
            "D": {"marks": (NO,)},
            "D1": {"marks": (NA,)},
            "D2": {"marks": (NA,)},
        },
    )
    entries, _, version, warnings = read_entries(pdf)
    by_id = {e.label: e for e in entries}
    assert [by_id[label].answer for label in ITEM_IDS] == [
        Answer.YES,
        Answer.NO,
        Answer.YES,
        Answer.YES,
        Answer.NO,
        Answer.NA,
        Answer.NA,
    ]
    assert all(e.warnings == () for e in entries)
    assert (version, warnings) == (VERSION, [])
    assert by_id["B6"].response == "We reuse an existing dataset, see Sec. 3."
    assert normalize_section_refs(by_id["B6"].response) == ["3"]
    assert by_id["C2"].question_text == "Did you discuss the experimental setup in full?"
    assert normalize_section_refs(by_id["C2"].response) == ["4.1", "F"]
    assert by_id["C3"].response is None
    assert by_id["D"].question_text == "Did you use this section?"
    assert by_id["D"].response is None


@pytest.mark.parametrize(
    "marks",
    [(YES, NO), (NO, YES), (YES, NA), (NA, NO), (YES, NO, NA)],
    ids=lambda marks: "+".join(marks),
)
def test_conflicting_marks_are_unparsed(tmp_path: Path, marks: tuple[str, ...]) -> None:
    items = _entries(make_checklist(tmp_path / "c.pdf", {"C3": {"marks": marks}}))
    assert items["C3"].answer is Answer.UNPARSED
    assert len(items["C3"].warnings) == 1
    assert "conflicting or unrecognised marks" in items["C3"].warnings[0]
    # The neighbours keep their own answers.
    assert items["C2"].answer is Answer.YES
    assert items["D"].answer is Answer.YES


def test_unanswered_checkbox_is_unparsed(tmp_path: Path) -> None:
    pdf = make_checklist(tmp_path / "c.pdf", {"B6": {"marks": (), "response": ("Section 3",)}})
    b6 = _entries(pdf)["B6"]
    assert b6.answer is Answer.UNPARSED
    assert b6.warnings == ("B6: checkbox left unanswered (no mark inside the box)",)
    # What the authors wrote is still reported.
    assert b6.response == "Section 3"


def test_unknown_glyph_in_checkbox_is_unparsed(tmp_path: Path) -> None:
    pdf = make_checklist(tmp_path / "c.pdf", {"A1": {"marks": ("●",)}})
    a1 = _entries(pdf)["A1"]
    assert a1.answer is Answer.UNPARSED
    assert "conflicting or unrecognised marks" in a1.warnings[0]


def test_answer_ignores_keywords_near_the_box(tmp_path: Path) -> None:
    pdf = make_checklist(
        tmp_path / "c.pdf",
        {
            "A1": {"marks": (YES,), "response": ("No. N/A, not applicable.",)},
            "B6": {"marks": (NO,), "response": ("Yes, see Section 3.",)},
            "C2": {"marks": (NA,), "response": ("Yes",)},
        },
    )
    items = _entries(pdf)
    assert [items[label].answer for label in ("A1", "B6", "C2")] == [
        Answer.YES,
        Answer.NO,
        Answer.NA,
    ]


def test_missing_footer_leaves_the_version_unknown(tmp_path: Path) -> None:
    entries, _, version, warnings = read_entries(make_checklist(tmp_path / "c.pdf", footer=False))
    assert version == "ARR Responsible NLP Checklist (unknown version)"
    assert warnings == ["checklist version footer not found"]
    assert {e.label: e.answer for e in entries if e.label in ITEM_IDS} == dict.fromkeys(
        ITEM_IDS, Answer.YES
    )


def _legend(sheet: Sheet, *, shaded: bool) -> None:
    top = sheet.y - 14
    sheet.text("How to read the checklist symbols:", x=101, size=9)
    sheet.y += 6
    for marks, meaning in [
        ((YES,), "the authors responded ‘yes’"),
        ((NO,), "the authors responded ‘no’"),
        ((NA,), "the authors indicated that the question does not apply to their work"),
        ((), "the authors did not respond to the checkbox question"),
    ]:
        sheet.box(marks, x=108)
        sheet.text(meaning, x=123, size=9)
        sheet.y += 6
    if shaded:
        sheet.page.draw_rect((91, top, 504, sheet.y), color=None, fill=(0.95, 0.95, 0.95))
    sheet.y += 20


@pytest.mark.parametrize("shaded", [True, False], ids=["shaded-legend", "unshaded-legend"])
def test_legend_glyphs_never_become_answers(tmp_path: Path, shaded: bool) -> None:
    doc = pymupdf.open()
    sheet = Sheet(doc)
    _legend(sheet, shaded=shaded)
    sheet.item("A1", (NO,), response=("Section 7",))
    sheet.header("D", (NA,))
    sheet.finish()
    doc.save(tmp_path / "c.pdf")

    entries, unlabelled, *_ = read_entries(tmp_path / "c.pdf")
    assert [(e.label, e.answer) for e in entries] == [("A1", Answer.NO), ("D", Answer.NA)]
    # The shaded box removes the legend outright; without it the four legend
    # boxes are seen but, having no item label, are never taken for answers.
    assert unlabelled == (0 if shaded else 4)
    assert entries[0].response == "Section 7"
    assert "the authors" not in entries[0].raw_text + entries[1].raw_text


def test_item_crossing_a_page_break_skips_the_footnote(tmp_path: Path) -> None:
    doc = pymupdf.open()
    first = Sheet(doc)
    first.item("D", (YES,), ("Did you use human annotators?",), ())
    first.y = 725.0
    first.box((NO,))
    first.text("D1. Did you report the full text of instructions given to")
    first.footnote(f"The Responsible NLP Checklist is adopted from NAACL 2022. {FOOTER}")
    first.finish()
    second = Sheet(doc)
    second.text("participants, including screenshots?")
    second.text("We only gave oral instructions, as noted in the", italic=True)
    second.text("Ethics Statement and Appendix C.", italic=True)
    second.y += 4
    second.item("D2", (NA,))
    second.finish()
    doc.save(tmp_path / "c.pdf")

    entries, _, version, _ = read_entries(tmp_path / "c.pdf")
    items = {e.label: e for e in entries}
    d1 = items["D1"]
    assert d1.answer is Answer.NO
    assert d1.question_text == (
        "Did you report the full text of instructions given to participants, including screenshots?"
    )
    assert d1.response == (
        "We only gave oral instructions, as noted in the Ethics Statement and Appendix C."
    )
    assert normalize_section_refs(d1.response) == ["ethics-statement", "C"]
    assert "NAACL" not in d1.raw_text
    assert version == VERSION
    assert (items["D"].answer, items["D2"].answer) == (Answer.YES, Answer.NA)
    assert items["D2"].response is None


def test_hyphenated_line_break_keeps_the_word_whole(tmp_path: Path) -> None:
    pdf = make_checklist(
        tmp_path / "c.pdf",
        {
            "C2": {
                "response": (
                    "All values are listed in the hyper-",
                    "parameter table of Appendix B.",
                )
            }
        },
    )
    c2 = _entries(pdf)["C2"]
    assert c2.response == "All values are listed in the hyper-parameter table of Appendix B."
    assert normalize_section_refs(c2.response) == ["B"]


# --------------------------------------------------------------------------
# Association logic over plain glyph records
# --------------------------------------------------------------------------


def glyph(
    text: str, x0: float, y0: float, x1: float, y1: float, *, italic: bool = False, page: int = 0
) -> Glyph:
    return Glyph(
        page=page, bbox=(x0, y0, x1, y1), text=text, size=y1 - y0, italic=italic, baseline=y1 - 2.5
    )


def box_at(y: float, x: float = 78.0, page: int = 0) -> Glyph:
    # Like MSAM10 in the real PDFs: 11pt wide, 14pt tall, sitting on the baseline.
    return Glyph(
        page=page, bbox=(x, y - 14.3, x + 11.2, y), text="□", size=14.3, italic=False, baseline=y
    )


def label_at(y: float, text: str, x: float = 92.3, page: int = 0) -> Glyph:
    return glyph(text, x, y - 8.3, x + 5.0 * len(text), y + 2.7, page=page)


def test_mark_must_sit_inside_the_box() -> None:
    glyphs = [
        box_at(100.0),
        label_at(100.0, "A1. Did you?"),
        # A tick on the same line, but right of the question instead of on the box.
        glyph("✓", 300.0, 91.7, 311.0, 102.7),
    ]
    entries, unlabelled = build_entries(glyphs)
    assert unlabelled == 0
    assert entries[0].answer is Answer.UNPARSED
    assert entries[0].warnings == ("A1: checkbox left unanswered (no mark inside the box)",)
    # The stray tick is ordinary text, not a mark.
    assert entries[0].raw_text == "□ A1. Did you? ✓"


def test_mark_belongs_to_the_box_it_overlaps_not_the_nearest_label() -> None:
    glyphs = [
        box_at(100.0),
        glyph("✓", 79.0, 83.7, 89.8, 98.0),
        label_at(100.0, "C2. First?"),
        box_at(113.5),
        glyph("✗", 79.1, 99.2, 89.9, 111.5),
        label_at(113.5, "C3. Second?"),
        box_at(127.0),
        glyph("N/A", 79.0, 120.2, 87.6, 125.2),
        label_at(127.0, "D1. Third?"),
        glyph("(left blank)", 92.0, 132.2, 140.0, 143.2, italic=True),
    ]
    entries, unlabelled = build_entries(glyphs)
    assert unlabelled == 0
    assert [(e.label, e.answer) for e in entries] == [
        ("C2", Answer.YES),
        ("C3", Answer.NO),
        ("D1", Answer.NA),
    ]
    assert [e.question_text for e in entries] == ["First?", "Second?", "Third?"]
    assert entries[2].response is None


def test_box_without_item_label_is_not_an_entry_but_ends_the_previous_one() -> None:
    glyphs = [
        box_at(100.0),
        glyph("✓", 79.0, 83.7, 89.8, 98.0),
        label_at(100.0, "A1. Did you?"),
        glyph("Section 7", 92.0, 105.2, 130.0, 116.2, italic=True),
        box_at(140.0),
        glyph("✗", 79.0, 123.7, 89.8, 138.0),
        label_at(140.0, "some other boxed line"),
        glyph("its continuation", 92.0, 145.2, 160.0, 156.2),
        # A label too far from its box to be on the checkbox row.
        box_at(180.0),
        label_at(180.0, "B6. Far away?", x=200.0),
    ]
    entries, unlabelled = build_entries(glyphs)
    assert unlabelled == 2
    assert len(entries) == 1
    assert (entries[0].label, entries[0].answer) == ("A1", Answer.YES)
    assert entries[0].raw_text == "□✓ A1. Did you?\nSection 7"


@pytest.mark.parametrize("pair", ["✓✓", "✓✗", "✗✗"])
def test_two_mark_glyphs_in_one_box_are_unparsed(pair: str) -> None:
    # Covers the repeated mark too: drawn into a real PDF, two identical glyphs
    # on the same spot are deduplicated by MuPDF's text extraction.
    glyphs = [
        box_at(100.0),
        glyph(pair[0], 78.5, 83.7, 84.5, 98.0),
        glyph(pair[1], 83.0, 83.7, 89.0, 98.0),
        label_at(100.0, "C3. Did you?"),
    ]
    entries, _ = build_entries(glyphs)
    assert entries[0].answer is Answer.UNPARSED
    assert entries[0].warnings == (f"C3: conflicting or unrecognised marks in checkbox: {pair!r}",)


def test_two_boxes_on_one_label_line_are_unparsed() -> None:
    glyphs = [
        box_at(100.0, x=64.0),
        glyph("✓", 65.0, 83.7, 75.8, 98.0),
        box_at(100.0, x=78.0),
        label_at(100.0, "D. Did you?"),
    ]
    entries, _ = build_entries(glyphs)
    assert entries[0].answer is Answer.UNPARSED
    assert entries[0].warnings == ("D: 2 checkboxes on the label line",)


def test_text_is_ordered_by_page_then_position() -> None:
    # Deliberately shuffled: reading order comes from geometry, not input order.
    glyphs = [
        glyph("on the next page.", 92.0, 87.0, 180.0, 98.0, italic=True, page=1),
        glyph("statistics?", 92.0, 60.0, 150.0, 71.0, page=1),
        label_at(700.0, "B6. Did you report"),
        glyph("We describe it", 92.0, 73.5, 170.0, 84.5, italic=True, page=1),
        box_at(700.0),
        glyph("✓", 79.0, 683.7, 89.8, 698.0),
    ]
    entries, _ = build_entries(glyphs)
    assert entries[0].answer is Answer.YES
    assert entries[0].question_text == "Did you report statistics?"
    assert entries[0].response == "We describe it on the next page."


# --------------------------------------------------------------------------
# normalize_section_refs
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Keyword + number.
        ("Section 4.2", ["4.2"]),
        ("Sec. 4.2", ["4.2"]),
        ("Sec. 4", ["4"]),
        ("Sec 4", ["4"]),
        ("Sect. 4.1", ["4.1"]),
        ("section 2.1", ["2.1"]),
        ("§4.2", ["4.2"]),
        ("§ 4.2", ["4.2"]),
        ("Subsection 4.3", ["4.3"]),
        ("Section 4.10", ["4.10"]),
        ("Section A", ["A"]),
        ("section A.2", ["A.2"]),
        ("Section3", ["3"]),
        ("section2", ["2"]),
        ("In section 5", ["5"]),
        ("Section 4.", ["4"]),
        # Appendices.
        ("Appendix A", ["A"]),
        ("App. A", ["A"]),
        ("In Appendix F", ["F"]),
        ("Appendix A.6.1", ["A.6.1"]),
        ("Appendices A and B", ["A", "B"]),
        ("Appendix", ["appendix"]),
        ("appendix", ["appendix"]),
        ("3 and Appendix", ["3", "appendix"]),
        # Bare labels: the whole response is a pointer list.
        ("A.6.1", ["A.6.1"]),
        ("4.1 and F", ["4.1", "F"]),
        ("A.1 & A.2", ["A.1", "A.2"]),
        ("3.1", ["3.1"]),
        ("5", ["5"]),
        ("1, 3", ["1", "3"]),
        ("4,5", ["4", "5"]),
        ("2 3", ["2", "3"]),
        ("3 and 4", ["3", "4"]),
        ("4,5,6", ["4", "5", "6"]),
        ("C.1", ["C.1"]),
        ("4.2 (Human Evaluation)", ["4.2"]),
        ("Main 4. Appendix C", ["4", "C"]),
        ("Main 4.4 4.5", ["4.4", "4.5"]),
        ("see A.6.1 for details", ["A.6.1"]),
        # Lists mixing kinds.
        ("Sections 3, 4, and 5", ["3", "4", "5"]),
        ("Sec. 3,4", ["3", "4"]),
        ("Sec. 3.2/3.3", ["3.2", "3.3"]),
        ("Sec 5.1; Sec 5.2", ["5.1", "5.2"]),
        ("Sec. 3 and Appendix A, B", ["3", "A", "B"]),
        ("3, 4, Appendix E", ["3", "4", "E"]),
        ("3,5,Appendix E,Appendix F", ["3", "5", "E", "F"]),
        ("10,Appendix F", ["10", "F"]),
        ("4.1 and Appendix B.1", ["4.1", "B.1"]),
        ("5.1, 5.2 and Appendix C", ["5.1", "5.2", "C"]),
        ("Section 5, Appendix C", ["5", "C"]),
        ("Section 4.9, Section 4.10 and Appendix D", ["4.9", "4.10", "D"]),
        ("Section5, Appendix A.8, Appendix A.9", ["5", "A.8", "A.9"]),
        (
            "Section 3.5 (Data Annotation and Verification), and Appendix D (Statistics)",
            ["3.5", "D"],
        ),
        # Ranges.
        ("Sections 3-5", ["3", "4", "5"]),
        ("Sections 3–5", ["3", "4", "5"]),
        ("§§3-5", ["3", "4", "5"]),
        ("Section 3.1 to 3.3", ["3.1", "3.2", "3.3"]),
        ("Sections 4.9-4.11", ["4.9", "4.10", "4.11"]),
        ("Appendix A-C", ["A", "B", "C"]),
        ("Appendix D.2-D.4", ["D.2", "D.3", "D.4"]),
        ("Appendix A.1-3", ["A.1", "A.2", "A.3"]),
        ("3-5", ["3", "4", "5"]),
        ("Sections 3.2-4.1", ["3.2", "4.1"]),
        ("Sections 5-3", ["5", "3"]),
        # Tables and figures.
        ("Table 2", ["table-2"]),
        ("Figure 3", ["figure-3"]),
        ("Fig. 3", ["figure-3"]),
        ("Tab. 4", ["table-4"]),
        ("Tables 2 and 3", ["table-2", "table-3"]),
        ("Figures 2-4", ["figure-2", "figure-3", "figure-4"]),
        ("Table A1", ["table-A1"]),
        ("Section 4.2 and Table 3", ["4.2", "table-3"]),
        ("Table 2 in Section 5", ["table-2", "5"]),
        ("Appendix B, Table 7", ["B", "table-7"]),
        # Section titles.
        ("Limitations section", ["limitations"]),
        ("the Limitations", ["limitations"]),
        ("Limitations", ["limitations"]),
        ("This paper has a Limitations section.", ["limitations"]),
        ("in the limitations section", ["limitations"]),
        ("Ethical Considerations", ["ethical-considerations"]),
        ("We include it in Ethical Considerations", ["ethical-considerations"]),
        ("Ethics Statement", ["ethics-statement"]),
        ("Section: Ethical Considerations", ["ethical-considerations"]),
        ("Section Limitations", ["limitations"]),
        ('Section "Data Collection"', ["data-collection"]),
        ("the Data Collection section", ["data-collection"]),
        ("Limitations and Ethical Considerations", ["limitations", "ethical-considerations"]),
        ("Broader Impact", ["broader-impact"]),
        ("Acknowledgments", ["acknowledgments"]),
        ("Section3Section: Ethical Considerations", ["3", "ethical-considerations"]),
        # Headings quoted as printed.
        ("9 Ethics", ["9"]),
        ("4.2 Implementation Details", ["4.2"]),
        ("5 Experimental Results", ["5"]),
        ("A.1 Data Statistics", ["A.1"]),
        ("B Data Construction and Initialization", ["B"]),
        ("Section 5.1 Datasets and Experimental Settings", ["5.1"]),
        ("7 Limitations", ["7"]),
        # Dedupe, order of appearance.
        ("Section 4, Section 4 and Sec. 4", ["4"]),
        ("Appendix B and Section 2, then Appendix B again", ["B", "2"]),
        ("Limitations section (the Limitations)", ["limitations"]),
        # Prose: only anchored pointers count.
        ("We describe the data in Section 3.1 (Datasets).", ["3.1"]),
        ("We used 3 annotators (Section 4)", ["4"]),
        ("We discuss limitations of our approach in Section 6", ["6"]),
        ("Section 4. We did 3 runs", ["4"]),
    ],
)
def test_normalize_section_refs(raw: str, expected: list[str]) -> None:
    assert normalize_section_refs(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "(left blank)",
        "N/A",
        "NA",
        "n/a",
        "Yes",
        "No",
        "Not applicable.",
        "We used 3 annotators",
        "3 annotators were hired",
        "We report accuracy of 4.2 and 5.1 points",
        "Yes, in 3.2",
        "We ran 5 seeds and report the mean.",
        "Results are averaged over 3 runs with 95% confidence intervals.",
        "GPT-4.1 was used",
        "20%",
        "3.5%",
        "2023",
        "Section 2023",
        "Section 4.25%",
        "3.2/3.3 of the data",
        "Line 300",
        "page 5",
        "Eq. 3",
        "Algorithm 1",
        "This section describes it",
        "We do not use human annotators.",
        "Due to the high cost of LLM calls, results are from a single run.",
        "We did not discuss the limitations of prior work.",
        "The annotators were paid $15 per hour.",
        "https://example.org/v2.1/data",
    ],
)
def test_normalize_section_refs_ignores_non_pointers(raw: str) -> None:
    assert normalize_section_refs(raw) == []


def test_find_section_refs_reports_spans_in_order() -> None:
    text = "See the Limitations section, Table 2 and Appendix B."
    refs = find_section_refs(text)
    assert [(text[r.start : r.end], r.ids) for r in refs] == [
        ("Limitations section", ("limitations",)),
        ("Table 2", ("table-2",)),
        ("Appendix B", ("B",)),
    ]
