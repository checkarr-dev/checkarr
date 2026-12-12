"""Every resolver outcome, on small synthetic manuscripts."""

from __future__ import annotations

import pytest

from arrcheck.schemas import ParsedManuscript, Section, TextSpan
from arrcheck.section_resolver import (
    RefOutcome,
    Resolution,
    ResolutionStatus,
    cited_span_ids,
    resolve_pointer,
)

# (section id, title, body paragraphs). Each section starts with its heading span.
Outline = list[tuple[str, str, list[str]]]

PAPER: Outline = [
    ("front", "Front Matter", ["A Paper About Things"]),
    ("abstract", "Abstract", ["We study things."]),
    ("1", "Introduction", ["Things matter."]),
    ("4", "Experiments", ["We run experiments."]),
    (
        "4.1",
        "Setup",
        [
            "We use ten seeds.",
            "Table 2: Dataset statistics.",
            "Table 2 shows the splits.",
            "Table 2.1: A sub-table that is not Table 2.",
        ],
    ),
    ("4.1.1", "Hyperparameters", ["Learning rate 1e-4."]),
    ("4.2", "Results", ["Figure 3: Accuracy per seed.", "Fig. 4. Loss curves."]),
    ("4.10", "Cost", ["It was cheap."]),
    ("40", "Not Section Four", ["Table 20: Not Table 2 either."]),
    ("6", "Conclusion", ["We conclude.", "Limitations. Our study covers English only."]),
    ("7", "Ethical Considerations", ["Annotators were paid."]),
    ("ethics", "Ethics", ["No personal data was collected."]),
    ("acknowledgments", "Acknowledgments", ["We thank the reviewers."]),
    ("references", "References", ["Doe et al. 2020."]),
    ("A", "Annotation Guidelines", ["Guideline text."]),
    ("A.1", "Results", ["More results."]),
    ("B", "Datasheet", ["Datasheet text."]),
]


def manuscript(outline: Outline) -> ParsedManuscript:
    spans: list[TextSpan] = []
    sections: list[Section] = []
    for section_id, title, paragraphs in outline:
        # A repeated id continues that section, as when the parser re-meets a label.
        section = next((s for s in sections if s.section_id == section_id), None)
        if section is None:
            level = 0 if section_id == "front" else section_id.count(".") + 1
            section = Section(
                section_id=section_id, title=title, level=level, start_page=1, span_ids=[]
            )
            sections.append(section)
            paragraphs = [title, *paragraphs]
        for text in paragraphs:
            n = len(spans)
            section.span_ids.append(f"s{n}")
            spans.append(
                TextSpan(
                    span_id=f"s{n}",
                    page=1,
                    section_id=section_id,
                    section_title=section.title,
                    text=text,
                    bbox=(0.0, 10.0 * n, 100.0, 10.0 * n + 9),
                    reading_order=n,
                )
            )
    return ParsedManuscript(
        paper_id="synthetic",
        title="A Paper About Things",
        num_pages=1,
        sections=sections,
        spans=spans,
        source_hash="0" * 64,
    )


def span_of(ms: ParsedManuscript, text: str) -> str:
    return next(span.span_id for span in ms.spans if span.text == text)


def resolve(justification: str | None, outline: Outline = PAPER) -> Resolution:
    return resolve_pointer(justification, manuscript(outline))


def without(*section_ids: str) -> Outline:
    return [entry for entry in PAPER if entry[0] not in section_ids]


# --------------------------------------------------------------------------
# One outcome at a time
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pointer", "sections"),
    [
        ("Section 1", ["1"]),
        ("Section 4", ["4", "4.1", "4.1.1", "4.2", "4.10"]),
        ("Sec. 4.1", ["4.1", "4.1.1"]),
        ("4.1.1", ["4.1.1"]),
        ("Section 4.10", ["4.10"]),
        ("Appendix A", ["A", "A.1"]),
        ("A.1", ["A.1"]),
        ("Sections 6-7", ["6", "7"]),
        ("Section 4.2 and Appendix B", ["4.2", "B"]),
        ("Acknowledgments", ["acknowledgments"]),
    ],
)
def test_exact_id_covers_the_section_and_its_subsections(pointer: str, sections: list[str]) -> None:
    resolution = resolve(pointer)
    assert resolution.status is ResolutionStatus.ALL_RESOLVED
    assert resolution.section_ids == sections
    assert {ref.outcome for ref in resolution.refs} == {RefOutcome.EXACT_ID}
    assert (resolution.span_ids, resolution.candidate_section_ids, resolution.unresolved) == (
        [],
        [],
        [],
    )


def test_exact_id_finds_subsections_of_a_parent_whose_heading_was_not_parsed() -> None:
    resolution = resolve("Section 4", without("4"))
    assert resolution.refs[0].outcome is RefOutcome.EXACT_ID
    assert resolution.section_ids == ["4.1", "4.1.1", "4.2", "4.10"]


@pytest.mark.parametrize(
    ("pointer", "ref", "sections"),
    [
        # The cited name is the title of a numbered section.
        ("Ethical Considerations", "ethical-considerations", ["7"]),
        ("the Datasheet section", "datasheet", ["B"]),
        # Number and plural do not matter; subsections come along.
        ('Section "Experiment"', "experiment", ["4", "4.1", "4.1.1", "4.2", "4.10"]),
        ("Section Annotation Guideline", "annotation-guideline", ["A", "A.1"]),
        # Spelling variant of an unnumbered heading.
        ("Acknowledgements", "acknowledgements", ["acknowledgments"]),
    ],
)
def test_title_match(pointer: str, ref: str, sections: list[str]) -> None:
    resolution = resolve(pointer)
    assert resolution.status is ResolutionStatus.ALL_RESOLVED
    assert [(r.ref, r.outcome) for r in resolution.refs] == [(ref, RefOutcome.TITLE)]
    assert resolution.section_ids == sections


def test_title_match_within_a_longer_title_when_unique() -> None:
    outline = [*without("6"), ("8", "Limitations and Future Work", ["English only."])]
    resolution = resolve("This paper has a Limitations section.", outline)
    assert resolution.refs[0].outcome is RefOutcome.TITLE
    assert resolution.section_ids == ["8"]
    assert "Limitations and Future Work" in resolution.refs[0].note


def test_title_shared_by_several_sections_is_ambiguous() -> None:
    resolution = resolve("the Results section")
    ref = resolution.refs[0]
    assert ref.outcome is RefOutcome.AMBIGUOUS
    assert (ref.section_ids, ref.span_ids) == ([], [])
    assert ref.candidate_section_ids == ["4.2", "A.1"]
    assert resolution.status is ResolutionStatus.PARTIAL
    assert resolution.section_ids == []
    assert resolution.candidate_section_ids == ["4.2", "A.1"]
    assert resolution.unresolved == []


def test_exact_title_beats_a_longer_title_containing_it() -> None:
    outline = [*PAPER, ("C", "Ethics Review Board", ["Approved."])]
    resolution = resolve('Section "Ethics"', outline)
    assert resolution.refs[0].outcome is RefOutcome.EXACT_ID
    assert resolution.section_ids == ["ethics"]


@pytest.mark.parametrize(
    ("pointer", "ref", "caption", "holder"),
    [
        ("Table 2", "table-2", "Table 2: Dataset statistics.", "4.1"),
        ("Figure 3", "figure-3", "Figure 3: Accuracy per seed.", "4.2"),
        ("Fig. 4", "figure-4", "Fig. 4. Loss curves.", "4.2"),
        ("Table 20", "table-20", "Table 20: Not Table 2 either.", "40"),
    ],
)
def test_caption_gives_the_caption_span_and_its_section(
    pointer: str, ref: str, caption: str, holder: str
) -> None:
    ms = manuscript(PAPER)
    resolution = resolve_pointer(pointer, ms)
    assert resolution.status is ResolutionStatus.ALL_RESOLVED
    assert [(r.ref, r.outcome) for r in resolution.refs] == [(ref, RefOutcome.CAPTION)]
    # Neither "Table 2 shows ..." in running text nor "Table 2.1"/"Table 20" count as Table 2.
    assert resolution.span_ids == [span_of(ms, caption)]
    assert resolution.section_ids == [holder]


def test_bare_appendix_with_several_roots_offers_them_all_as_candidates() -> None:
    resolution = resolve("Appendix")
    ref = resolution.refs[0]
    assert (ref.ref, ref.outcome) == ("appendix", RefOutcome.APPENDIX)
    assert ref.section_ids == []
    assert ref.candidate_section_ids == ["A", "A.1", "B"]
    assert resolution.status is ResolutionStatus.PARTIAL
    assert resolution.unresolved == []


def test_bare_appendix_with_one_root_is_resolved() -> None:
    outline = [*without("A", "A.1", "B"), ("A", "Appendix", []), ("A.1", "Details", ["More."])]
    resolution = resolve("see the appendix", outline)
    assert resolution.refs[0].outcome is RefOutcome.APPENDIX
    assert resolution.status is ResolutionStatus.ALL_RESOLVED
    assert resolution.section_ids == ["A", "A.1"]


def test_appendix_roots_are_lettered_sections_that_run_past_the_references() -> None:
    outline = [
        ("1", "Introduction", ["Things matter."]),
        # A stray early heading that the parser labelled "B": its id is reused by
        # the real appendix B, so the section extends beyond the references.
        ("B", "Stray", ["Not an appendix yet."]),
        # Lettered but entirely before the references: not an appendix.
        ("V", "Validity", ["A mis-read heading."]),
        ("references", "References", ["Doe et al. 2020."]),
        ("A", "Prompts", ["Prompt text."]),
        ("B", "Stray", ["Real appendix B text."]),
    ]
    resolution = resolve("Appendix", outline)
    assert resolution.refs[0].candidate_section_ids == ["B", "A"]


def test_bare_appendix_without_any_appendix_is_unresolved() -> None:
    resolution = resolve("Appendix", without("A", "A.1", "B"))
    assert resolution.refs[0].outcome is RefOutcome.UNRESOLVED
    assert resolution.status is ResolutionStatus.NONE


@pytest.mark.parametrize(
    ("pointer", "raw", "ref", "outcome", "sections"),
    [
        # "9" does not exist; the unnumbered section is called exactly "Ethics".
        ("9 Ethics", "9 Ethics", "9", RefOutcome.TITLE, ["ethics"]),
        ("Section 9 (Annotation Guidelines)", "Section 9", "9", RefOutcome.TITLE, ["A", "A.1"]),
        ("Section 12: Datasheet", "Section 12", "12", RefOutcome.TITLE, ["B"]),
        ('Appendix C "Datasheet"', "Appendix C", "C", RefOutcome.TITLE, ["B"]),
        ("C Annotation Guidelines", "C Annotation Guidelines", "C", RefOutcome.TITLE, ["A", "A.1"]),
        ("Section 5 Setup and Appendix B", "Section 5", "5", RefOutcome.TITLE, ["4.1", "4.1.1"]),
        ("Appendix D (Results)", "Appendix D", "D", RefOutcome.AMBIGUOUS, []),
    ],
)
def test_missing_number_falls_back_to_the_title_named_beside_it(
    pointer: str, raw: str, ref: str, outcome: RefOutcome, sections: list[str]
) -> None:
    resolution = resolve(pointer)
    named = resolution.refs[0]
    assert (named.ref, named.raw, named.outcome) == (ref, raw, outcome)
    assert named.section_ids == sections
    assert named.note.startswith(f"no section {ref}; ")


def test_missing_number_falls_back_to_a_run_in_heading() -> None:
    ms = manuscript(PAPER)
    resolution = resolve_pointer("8 Limitations", ms)
    assert resolution.refs[0].outcome is RefOutcome.INLINE_HEADING
    assert resolution.span_ids == [span_of(ms, "Limitations. Our study covers English only.")]


def test_existing_number_wins_over_the_named_title() -> None:
    resolution = resolve("7 Datasheet")
    assert resolution.refs[0].outcome is RefOutcome.EXACT_ID
    assert resolution.section_ids == ["7"]


@pytest.mark.parametrize(
    "pointer",
    [
        # No such number, and the words beside it name no section.
        "Section 9",
        "9 Annotation",
        "Section 9 (see the supplementary zip)",
        # Only the last id of a list carries the title that follows it.
        "Sections 9 and 12",
    ],
)
def test_missing_number_without_a_matching_title_is_unresolved(pointer: str) -> None:
    resolution = resolve(pointer)
    assert {ref.outcome for ref in resolution.refs} == {RefOutcome.UNRESOLVED}
    assert resolution.status is ResolutionStatus.NONE


@pytest.mark.parametrize(
    "heading",
    ["Limitations. We only study English.", "Limitations: we only study English.", "Limitation."],
)
def test_run_in_heading_gives_a_span_level_target(heading: str) -> None:
    outline = [*without("6"), ("6", "Conclusion", ["We conclude.", heading, "Unrelated text."])]
    ms = manuscript(outline)
    resolution = resolve_pointer("This paper has a Limitations section.", ms)
    ref = resolution.refs[0]
    assert (ref.ref, ref.raw, ref.outcome) == (
        "limitations",
        "Limitations section",
        RefOutcome.INLINE_HEADING,
    )
    assert resolution.status is ResolutionStatus.ALL_RESOLVED
    assert resolution.span_ids == [span_of(ms, heading)]
    # The paragraph is the target, not the Conclusion section around it.
    assert resolution.section_ids == []
    assert cited_span_ids(resolution, ms) == [span_of(ms, heading)]


def test_run_in_heading_must_be_the_cited_name_alone() -> None:
    outline = [
        *without("6"),
        ("6", "Conclusion", ["Limitations of prior work. They are many.", "The limitations. Yes."]),
    ]
    resolution = resolve("This paper has a Limitations section.", outline)
    assert resolution.refs[0].outcome is RefOutcome.UNRESOLVED


def test_section_title_beats_run_in_heading() -> None:
    outline = [*PAPER, ("limitations", "Limitations", ["English only."])]
    resolution = resolve("the Limitations", outline)
    assert resolution.refs[0].outcome is RefOutcome.EXACT_ID
    assert (resolution.section_ids, resolution.span_ids) == (["limitations"], [])


@pytest.mark.parametrize(
    ("pointer", "ref"),
    [
        ("Section 5", "5"),
        ("Section 4.3", "4.3"),
        ("4.1.2", "4.1.2"),
        ("Appendix C", "C"),
        ("Table 7", "table-7"),
        ("Figure 2", "figure-2"),
        ("Broader Impact", "broader-impact"),
        ("Ethics Statement", "ethics-statement"),
        ("Sections 46", "46"),
    ],
)
def test_unresolved_keeps_the_raw_text_and_guesses_nothing(pointer: str, ref: str) -> None:
    resolution = resolve(pointer)
    assert resolution.status is ResolutionStatus.NONE
    assert (resolution.section_ids, resolution.span_ids, resolution.candidate_section_ids) == (
        [],
        [],
        [],
    )
    assert [(r.ref, r.raw, r.outcome) for r in resolution.unresolved] == [
        (ref, pointer, RefOutcome.UNRESOLVED)
    ]
    assert cited_span_ids(resolution, manuscript(PAPER)) == []


# --------------------------------------------------------------------------
# Whole items
# --------------------------------------------------------------------------


@pytest.mark.parametrize("justification", [None, "We do not use human annotators.", "(none)"])
def test_no_pointer(justification: str | None) -> None:
    resolution = resolve(justification)
    assert resolution.status is ResolutionStatus.NO_POINTER
    assert resolution.model_dump(mode="json") == {
        "status": "no_pointer",
        "refs": [],
        "section_ids": [],
        "span_ids": [],
        "candidate_section_ids": [],
        "unresolved": [],
    }


def test_mixed_item_reports_each_ref_and_a_partial_status() -> None:
    ms = manuscript(PAPER)
    text = "See Section 4.2, Table 2, Section 9, the Limitations and Appendix B (Datasheet)."
    resolution = resolve_pointer(text, ms)
    assert [(r.ref, r.raw, r.outcome) for r in resolution.refs] == [
        ("4.2", "Section 4.2", RefOutcome.EXACT_ID),
        ("table-2", "Table 2", RefOutcome.CAPTION),
        ("9", "Section 9", RefOutcome.UNRESOLVED),
        ("limitations", "Limitations", RefOutcome.INLINE_HEADING),
        ("B", "Appendix B", RefOutcome.EXACT_ID),
    ]
    assert resolution.status is ResolutionStatus.PARTIAL
    # Document order, whatever the order of the pointers.
    assert resolution.section_ids == ["4.1", "4.2", "B"]
    table, limitations = (
        span_of(ms, "Table 2: Dataset statistics."),
        span_of(ms, "Limitations. Our study covers English only."),
    )
    assert resolution.span_ids == [table, limitations]
    assert [r.ref for r in resolution.unresolved] == ["9"]

    cited = cited_span_ids(resolution, ms)
    sections = {s.section_id: s for s in ms.sections}
    assert cited == sorted(cited, key=lambda span_id: int(span_id[1:]))
    assert set(cited) == {
        *sections["4.1"].span_ids,
        *sections["4.2"].span_ids,
        *sections["B"].span_ids,
        limitations,
    }


def test_candidates_already_resolved_by_another_ref_are_not_listed_twice() -> None:
    resolution = resolve("Appendix A and the Appendix")
    assert resolution.section_ids == ["A", "A.1"]
    assert resolution.candidate_section_ids == ["B"]
    assert resolution.status is ResolutionStatus.PARTIAL


def test_resolution_round_trips_through_json() -> None:
    resolution = resolve("Section 4.2, Table 2, Appendix and Section 9")
    assert Resolution.model_validate_json(resolution.model_dump_json()) == resolution
