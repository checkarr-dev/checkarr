from pathlib import Path

import pymupdf
import pytest

from arrcheck.grounder import ground_quote, ground_quotes, refine_bbox
from arrcheck.schemas import BBox, EvidenceMatch, ParsedManuscript, TextSpan


def _span(
    order: int,
    text: str,
    *,
    page: int = 1,
    section_id: str = "methods",
    bbox: BBox = (10.0, 20.0, 150.0, 40.0),
) -> TextSpan:
    return TextSpan(
        span_id=f"p{page}-b{order}",
        reading_order=order,
        text=text,
        page=page,
        section_id=section_id,
        section_title=section_id.title(),
        bbox=bbox,
    )


def _manuscript(*spans: TextSpan) -> ParsedManuscript:
    return ParsedManuscript(
        paper_id="fixture",
        title="Grounding fixture",
        num_pages=max((span.page for span in spans), default=1),
        sections=[],
        spans=list(spans),
        source_hash="0" * 64,
    )


def _assert_unlocated(match: EvidenceMatch) -> None:
    assert not match.verified
    assert match.page is None
    assert match.section_id is None
    assert match.bbox is None
    assert match.span_ids == []


def test_exact_quote_in_one_span():
    manuscript = _manuscript(
        _span(0, "The table reports sample sizes."),
        _span(1, "For each experiment, we used three independent random seeds."),
        _span(2, "We discuss the results below."),
    )
    quote = "we used three independent random seeds"

    assert ground_quote(quote, manuscript) == EvidenceMatch(
        quote=quote,
        page=1,
        section_id="methods",
        bbox=(10.0, 20.0, 150.0, 40.0),
        match_score=1.0,
        verified=True,
        span_ids=["p1-b1"],
    )


def test_quote_crosses_spans_in_reading_order():
    manuscript = _manuscript(
        _span(2, "three additional raters. The results follow.", bbox=(15.0, 45.0, 120.0, 60.0)),
        _span(0, "We excluded all pilot runs."),
        _span(1, "We recruited\nand trained", bbox=(10.0, 20.0, 150.0, 40.0)),
    )

    match = ground_quote("We recruited and trained three additional raters.", manuscript)

    assert match.verified
    assert match.match_score == 1.0
    assert match.span_ids == ["p1-b1", "p1-b2"]
    assert match.bbox == (10.0, 20.0, 150.0, 60.0)


def test_cross_page_quote_uses_first_page_geometry_and_section():
    manuscript = _manuscript(
        _span(0, "We removed duplicate entries", page=2, bbox=(450.0, 80.0, 490.0, 270.0)),
        _span(1, "and checked for missing fields", page=2, bbox=(420.0, 85.0, 460.0, 280.0)),
        _span(2, "before fitting the model.", page=3, section_id="results"),
    )

    match = ground_quote(
        "We removed duplicate entries and checked for missing fields before fitting the model.",
        manuscript,
    )

    assert match.verified
    assert match.page == 2
    assert match.section_id == "methods"
    assert match.bbox == (420.0, 80.0, 490.0, 280.0)
    assert match.span_ids == ["p2-b0", "p2-b1", "p3-b2"]


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("We conﬁrmed this exam- ple in a second trial.", "We confirmed this example in a second trial."),
        ("The ‘pilot’ study\n  used\u00a0“blind” raters—see our appendix.",
         "The 'pilot' study used \"blind\" raters-see our appendix."),
        ("STRASSE was the label in Cafe\u0301 trials.", "Straße was the label in Café trials."),
    ],
)
def test_normalization_recovers_exact_matches(text: str, quote: str):
    match = ground_quote(quote, _manuscript(_span(0, text)))

    assert match.verified
    assert match.match_score == 1.0
    assert match.span_ids == ["p1-b0"]
    assert match.quote == quote


@pytest.mark.parametrize(("text", "quote"), [
    ("We tested a state-of-\nthe-art encoder on several benchmarks.",
     "We tested a state-of-the-art encoder on several benchmarks."),
    ("We used a fine-\ntuned encoder on several benchmarks.",
     "We used a finetuned encoder on several benchmarks."),
    ("We used a fine-tuned encoder on several benchmarks.",
     "We used a fine-\ntuned encoder on several benchmarks."),
    ("We used an experimen-\ntal fine-\ntuned encoder on several benchmarks.",
     "We used an experimental fine-tuned encoder on several benchmarks."),
    ("We used an experimental fine-tuned encoder on several benchmarks.",
     "We used an experimen-\ntal fine-\ntuned encoder on several benchmarks."),
    ("We used a fine‑\ntuned encoder on several benchmarks.",
     "We used a fine-tuned encoder on several benchmarks."),
])
def test_wrap_can_retain_or_drop_hyphen_at_each_join(text: str, quote: str):
    match = ground_quote(quote, _manuscript(_span(0, text)))

    assert match.verified
    assert 0.92 <= match.match_score <= 1.0
    assert match.span_ids == ["p1-b0"]


def test_hyphenation_choices_are_still_ambiguous_across_locations():
    quote = "We used a fine-tuned encoder on several benchmarks."
    ms = _manuscript(
        _span(0, "We used a finetuned encoder on several benchmarks."),
        _span(1, "We used a fine-\ntuned encoder on several benchmarks.", page=2),
    )

    match = ground_quote(quote, ms)

    _assert_unlocated(match)
    assert match.match_score == pytest.approx(1 - 1 / len(quote))


def test_missing_parser_hyphen_is_extraction_equivalent():
    ms = _manuscript(_span(0, "We evaluated a stateofthe-art encoder on several benchmarks."))
    quote = "We evaluated a state-of-the-art encoder on several benchmarks."

    match = ground_quote(quote, ms)

    assert match.verified
    assert match.match_score == pytest.approx(1 - 2 / len(quote))


def test_hyphenation_can_cross_a_span_separator():
    manuscript = _manuscript(
        _span(0, "We tested the experimen-"),
        _span(1, "tal design on several benchmarks."),
    )

    match = ground_quote("We tested the experimental design on several benchmarks.", manuscript)

    assert match.verified
    assert match.match_score == 1.0
    assert match.span_ids == ["p1-b0", "p1-b1"]


def test_duplicate_exact_passages_have_no_location():
    quote = "We removed duplicate entries from the data."
    manuscript = _manuscript(_span(0, quote), _span(1, quote, page=2))

    match = ground_quote(quote, manuscript)

    _assert_unlocated(match)
    assert match.match_score == 1.0


def test_overlapping_exact_occurrences_in_one_span_are_ambiguous():
    quote = "naive baseline naive baseline"
    manuscript = _manuscript(_span(0, "naive baseline naive baseline naive baseline"))

    match = ground_quote(quote, manuscript)

    _assert_unlocated(match)
    assert match.match_score == 1.0


def test_rotated_page_span_uses_provided_page_space_box():
    # This is already the page-space box of a narrow, vertically oriented span.
    manuscript = _manuscript(
        _span(0, "Rater disagreements were resolved by consensus.", bbox=(690.0, 52.0, 712.0, 345.0)),
    )

    match = ground_quote("disagreements were resolved by consensus", manuscript)

    assert match.verified
    assert match.bbox == (690.0, 52.0, 712.0, 345.0)


@pytest.mark.parametrize("quote", ["annotator calibration sessions", "we ran the test", "  \n"])
def test_short_quotes_have_no_location(quote: str):
    manuscript = _manuscript(_span(0, "After annotator calibration sessions, we ran the test."))

    _assert_unlocated(ground_quote(quote, manuscript))


def test_empty_manuscript_has_no_location():
    match = ground_quote("We used three independent random seeds.", _manuscript())

    _assert_unlocated(match)
    assert match.match_score == 0.0


def test_ground_quotes_preserves_order_and_repetitions():
    first = "We recruited three annotators for the pilot."
    second = "We measured agreement across all annotators."
    manuscript = _manuscript(_span(0, first), _span(1, second))

    matches = ground_quotes(iter([second, first, second]), manuscript)

    assert [match.quote for match in matches] == [second, first, second]
    assert [match.span_ids for match in matches] == [["p1-b1"], ["p1-b0"], ["p1-b1"]]


def test_fuzzy_punctuation_is_accepted_across_spans():
    manuscript = _manuscript(
        _span(0, "Rater disagreements were"),
        _span(1, "resolved by consensus."),
    )
    quote = "Rater disagreements were resolved, by consensus."

    match = ground_quote(quote, manuscript)

    assert match.verified
    assert match.match_score == pytest.approx(1 - 1 / 48)
    assert match.span_ids == ["p1-b0", "p1-b1"]


def test_fuzzy_match_below_custom_threshold_is_unlocated():
    quote = "Rater disagreements were resolved, by consensus."
    manuscript = _manuscript(_span(0, "Rater disagreements were resolved by consensus."))

    match = ground_quote(quote, manuscript, min_score=0.99)

    _assert_unlocated(match)
    assert match.match_score == pytest.approx(1 - 1 / 48)


def test_fuzzy_near_ties_in_one_span_are_ambiguous():
    quote = "We excluded duplicate records, before fitting the classification model."
    manuscript = _manuscript(_span(
        0,
        "We excluded duplicate records before fitting the classification model. "
        "We excluded duplicate records; before fitting the classification model.",
    ))

    match = ground_quote(quote, manuscript)

    _assert_unlocated(match)
    assert match.match_score == pytest.approx(1 - 1 / len(quote))


def test_fuzzy_boundary_variants_of_one_occurrence_are_not_ambiguous():
    quote = "We excluded duplicate records, before fitting the classification model."
    manuscript = _manuscript(_span(
        0,
        "The protocol stated: (We excluded duplicate records before fitting the classification model.)",
    ))

    match = ground_quote(quote, manuscript)

    assert match.verified
    assert match.span_ids == ["p1-b0"]
    assert match.match_score == pytest.approx(1 - 1 / len(quote))


def test_unique_exact_quote_wins_over_nearby_fuzzy_match():
    quote = "We excluded duplicate records before fitting the classification model."
    manuscript = _manuscript(
        _span(0, "We excluded duplicate records before fitting the classification modal."),
        _span(1, quote, page=2),
    )

    match = ground_quote(quote, manuscript)

    assert match.verified
    assert match.match_score == 1.0
    assert match.span_ids == ["p2-b1"]


def test_fabricated_quote_has_no_location():
    manuscript = _manuscript(_span(0, "Rater disagreements were resolved by consensus."))

    match = ground_quote("Each volunteer received a signed certificate.", manuscript)

    _assert_unlocated(match)
    assert 0 < match.match_score < 0.92


def test_true_fragment_does_not_ground_a_fabricated_extension():
    manuscript = _manuscript(_span(0, "Rater disagreements were resolved by consensus."))

    match = ground_quote(
        "Rater disagreements were resolved by consensus with binding international oversight.",
        manuscript,
    )

    _assert_unlocated(match)
    assert 0 <= match.match_score < 0.92


def test_overlapping_fuzzy_occurrences_can_be_distinct():
    manuscript = _manuscript(_span(0, "naive baseline naive baseline naive baseline"))

    match = ground_quote("naive baseline, naive baseline", manuscript)

    _assert_unlocated(match)
    assert match.match_score == pytest.approx(1 - 1 / 30)


@pytest.mark.parametrize(("text", "quote"), [
    (
        "Unpaid annotators reviewed every submission in the evaluation.",
        "paid annotators reviewed every submission in the evaluation.",
    ),
    (
        "We paid annotators for completing the testing phase.",
        "We paid annotators for completing the test",
    ),
    (
        "All participants were required to retest every case.",
        "All participants were required to re",
    ),
    (
        "We did not recruit human annotators or pay any human participants for this experiment.",
        "We did recruit human annotators or pay any human participants for this experiment.",
    ),
    (
        "We recruited 30 annotators to independently review each submission.",
        "We recruited 3 annotators to independently review each submission.",
    ),
    (
        "Rater disagreements were resolved by consensus.",
        "Rater disagreements were reslved by consensus.",
    ),
    (
        "We recorded a mean score of -3 for the final benchmark.",
        "We recorded a mean score of 3 for the final benchmark.",
    ),
    (
        "We recorded a mean score of 3.5 for the final benchmark.",
        "We recorded a mean score of 3,5 for the final benchmark.",
    ),
    (
        "We recruited volunteers from 30% of the eligible schools.",
        "We recruited volunteers from 30 of the eligible schools.",
    ),
    (
        "The baseline achieved an average improvement of 30% across trials.",
        "The baseline achieved an average improvement of 30 across trials.",
    ),
    (
        "The model reaches an overall accuracy of 30% on this benchmark.",
        "The model reaches an overall accuracy of 30",
    ),
    (
        "The model reaches an overall accuracy of 30 % on this benchmark.",
        "The model reaches an overall accuracy of 30",
    ),
    (
        "We paid each volunteer $30 for an hour of annotation work.",
        "30 for an hour of annotation work.",
    ),
    (
        "We observed a mean change of .5 points during the final round.",
        "We observed a mean change of 5 points during the final round.",
    ),
])
def test_changed_word_tokens_are_never_verified(text: str, quote: str):
    match = ground_quote(quote, _manuscript(_span(0, text)))

    _assert_unlocated(match)


@pytest.mark.parametrize("quantity", ["30%", "30 ± 2", "<30", ">30", "=30", "$30", "+30", "-30", "3.5"])
def test_fuzzy_matching_preserves_quantity_symbols(quantity: str):
    source = f"The observed value was {quantity} across all three trials."
    quote = f"The observed value was {quantity}, across all three trials."

    match = ground_quote(quote, _manuscript(_span(0, source)))

    assert match.verified
    assert match.match_score == pytest.approx(1 - 1 / len(quote))


def test_valid_exact_location_is_not_confused_by_inside_word_duplicate():
    quote = "paid annotators reviewed every submission"
    manuscript = _manuscript(
        _span(0, "Unpaid annotators reviewed every submission."),
        _span(1, f"We {quote}.", page=2),
    )

    match = ground_quote(quote, manuscript)

    assert match.verified
    assert match.match_score == 1.0
    assert match.span_ids == ["p2-b1"]


@pytest.mark.parametrize("rotation", [0, 90])
def test_pdf_geometry_highlights_only_quoted_words(tmp_path: Path, rotation: int):
    quote = "independent reviewers resolved every disagreement"
    paragraph = (
        "We ran a preliminary review before the main study.\n"
        f"Note: {quote}. Next, we compared the labels.\n"
        "The last line is outside the quote."
    )
    path = tmp_path / "paragraph.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=640, height=450)
        page.insert_text((65, 120), paragraph, fontsize=11)
        page.set_rotation(rotation)
        pdf.save(path)

    with pymupdf.open(path) as pdf:
        page = pdf[0]
        (block,) = page.get_text("blocks")
        paragraph_bbox = tuple(block[:4])
        words = [word for word in page.get_text("words") if word[6] == 1 and 1 <= word[7] <= 5]
        expected = (
            min(word[0] for word in words), min(word[1] for word in words),
            max(word[2] for word in words), max(word[3] for word in words),
        )
        ms = _manuscript(_span(0, paragraph, bbox=paragraph_bbox))
        coarse = ground_quote(quote, ms)
        refined = refine_bbox(coarse, pdf)
        assert not pdf.is_closed

    assert coarse.bbox == paragraph_bbox
    assert refined.bbox == pytest.approx(expected)
    assert refined.bbox[1] > paragraph_bbox[1] and refined.bbox[3] < paragraph_bbox[3]
    assert ground_quote(quote, ms, pdf_path=path) == refined
    assert ground_quotes([quote], ms, pdf_path=path) == [refined]
    assert refine_bbox(coarse, path) == refined


def test_pdf_geometry_for_cross_page_quote_is_first_page_only(tmp_path: Path):
    first = "Prior text is not quoted.\nIndependent reviewers resolved every disagreement"
    second = "before publishing results. This is outside the quote."
    quote = "Independent reviewers resolved every disagreement before publishing results."
    path = tmp_path / "cross_page.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((65, 420), first, fontsize=11)
        pdf.new_page().insert_text((65, 80), second, fontsize=11)
        pdf.save(path)
        first_page = pdf[0]
        words = [word for word in first_page.get_text("words") if word[6] == 1]
        expected = (
            min(word[0] for word in words), min(word[1] for word in words),
            max(word[2] for word in words), max(word[3] for word in words),
        )
        ms = _manuscript(
            _span(0, first, bbox=tuple(first_page.get_text("blocks")[0][:4])),
            _span(1, second, page=2, section_id="results", bbox=tuple(pdf[1].get_text("blocks")[0][:4])),
        )

    match = ground_quote(quote, ms, pdf_path=path)

    assert match.verified
    assert match.page == 1
    assert match.section_id == "methods"
    assert match.span_ids == ["p1-b0", "p2-b1"]
    assert match.bbox == pytest.approx(expected)
    assert refine_bbox(ground_quote(quote, ms), path) == match
