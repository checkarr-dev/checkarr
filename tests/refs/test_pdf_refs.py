"""Tests for splitting the PDF reference list into cited references."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from arrcheck.grounder import ground_quotes
from arrcheck.pdf_parser import parse_manuscript
from arrcheck.refs import pdf_refs
from arrcheck.refs.model import RefLocation
from arrcheck.refs.pdf_refs import pdf_references, references_section
from arrcheck.schemas import BBox, ParsedManuscript, Section, TextSpan
from tests.precheck.builders import make_ms



def _refs_ms(
    lines: list[tuple[float, str] | tuple[int, float, str]], page: int = 3
) -> ParsedManuscript:
    """Manuscript with an intro and a References section of line spans.

    A line is (x0, text) on `page` or (page, x0, text); x0 >= 300 is a right-column line.
    """
    spans = [
        TextSpan(
            span_id="p1-b0",
            page=1,
            section_id="1",
            section_title="Introduction",
            text="We study things.",
            bbox=(72.0, 72.0, 290.0, 86.0),
            reading_order=0,
        ),
        TextSpan(
            span_id=f"p{page}-b0",
            page=page,
            section_id="references",
            section_title="References",
            text="References",
            bbox=(72.0, 60.0, 130.0, 70.0),
            reading_order=1,
        ),
    ]
    for i, line in enumerate(lines, start=1):
        line_page, x0, text = line if len(line) == 3 else (page, *line)
        y0 = 72.0 + i * 12.0
        x1 = 526.0 if x0 >= 300 else 290.0
        bbox: BBox = (x0, y0, x1, y0 + 10.0)
        spans.append(
            TextSpan(
                span_id=f"p{line_page}-b{i}",
                page=line_page,
                section_id="references",
                section_title="References",
                text=text,
                bbox=bbox,
                reading_order=len(spans),
            )
        )
    last_page = max(s.page for s in spans)
    sections = [
        Section(
            section_id="1",
            title="1 Introduction",
            level=1,
            start_page=1,
            span_ids=["p1-b0"],
        ),
        Section(
            section_id="references",
            title="References",
            level=1,
            start_page=page,
            span_ids=[s.span_id for s in spans[1:]],
        ),
    ]
    return ParsedManuscript(
        paper_id="synthetic",
        title="Synthetic",
        num_pages=last_page,
        sections=sections,
        spans=spans,
        source_hash="0" * 64,
    )


def test_hanging_indent_split() -> None:
    ms = _refs_ms(
        [
            (72.0, "Josh Achiam, Steven Adler, Sandhini Agarwal, Lama"),
            (
                83.0,
                (
                    "Ahmad, Ilge Akkaya, and 1 others. 2023. Gpt-4 technical report. "
                    "arXiv preprint arXiv:2303.08774."
                ),
            ),
            (
                72.0,
                "Alon Albalak, Duy Phung. 2024. A survey on data selection. In Findings of EMNLP.",
            ),
        ]
    )
    refs = pdf_references(ms)
    assert len(refs) == 2
    first = refs[0]
    assert first.origin == "pdf"
    assert first.key == "pdf:1"
    assert first.title == "Gpt-4 technical report"
    assert first.year == 2023
    assert first.arxiv_id == "2303.08774"
    assert first.authors_truncated is True
    assert first.truncated_count is None  # acl_natbib prints "and 1 others" for "and others"
    assert first.authors[:4] == [
        "Josh Achiam",
        "Steven Adler",
        "Sandhini Agarwal",
        "Lama Ahmad",
    ]
    assert first.raw.startswith("Josh Achiam") and first.raw.endswith(
        "arXiv:2303.08774."
    )
    assert first.location is not None and first.location.page == 3
    second = refs[1]
    assert second.key == "pdf:2"
    assert second.title == "A survey on data selection"
    assert second.venue == "In Findings of EMNLP."


def test_hyphen_rejoin() -> None:
    ms = _refs_ms(
        [
            (72.0, "Joshua Ainslie, Sumit Sang-"),
            (
                83.0,
                "hai. 2023. Gqa: Training generalized multi-query models. In Proc. of EMNLP.",
            ),
        ]
    )
    [ref] = pdf_references(ms)
    assert ref.authors == ["Joshua Ainslie", "Sumit Sanghai"]
    assert ref.title.startswith("Gqa: Training")


def test_hyphen_kept_before_uppercase() -> None:
    ms = _refs_ms(
        [
            (72.0, "Kim Sang-"),
            (83.0, "Hai. 2023. A title here. In Proc. of ACL."),
        ]
    )
    [ref] = pdf_references(ms)
    assert ref.authors == ["Kim Sang-Hai"]


def test_hyphen_kept_after_acronym() -> None:
    ms = _refs_ms(
        [
            (72.0, "Bo Ni and Yu Wang. 2026. A survey on LLM-"),
            (83.0, "based conversational user simulation. In Proc. of EACL."),
        ]
    )
    [ref] = pdf_references(ms)
    assert ref.title == "A survey on LLM-based conversational user simulation"


def test_title_hyphenated_puts_back_hyphen_dropped_between_lines() -> None:
    ms = _refs_ms(
        [
            (72.0, "Liang Wang and Furu Wei. 2024. Text embeddings by weakly-"),
            (83.0, "supervised contrastive pre-training."),
        ]
    )
    [ref] = pdf_references(ms)
    assert ref.title == "Text embeddings by weaklysupervised contrastive pre-training"
    assert ref.title_hyphenated == "Text embeddings by weakly-supervised contrastive pre-training"


def test_title_hyphenated_from_joins_the_parser_made_inside_a_span() -> None:
    text = " Ilya Loshchilov and Frank Hutter. 2019. Decoupled weight decay regularization. In ICLR."
    ms = _refs_ms([(72.0, text)])
    ms.spans[2].hyphen_joins.append(text.index("pled"))  # offset in the unstripped text
    [ref] = pdf_references(ms)
    assert ref.title == "Decoupled weight decay regularization"
    assert ref.title_hyphenated == "Decou-pled weight decay regularization"


def test_no_title_hyphenated_without_joins_in_the_title() -> None:
    ms = _refs_ms([(72.0, "Joshua Ainslie, Sumit Sang-"), (83.0, "hai. 2023. Gqa: Training models. In EMNLP.")])
    [ref] = pdf_references(ms)
    assert ref.authors == ["Joshua Ainslie", "Sumit Sanghai"]
    assert ref.title_hyphenated == ""


@pytest.mark.parametrize(
    ("first", "second", "doi"),
    [
        ("2023. Title one. In ACL. doi:10.18653/v1/2023.acl-", "long.1", "10.18653/v1/2023.acl-long.1"),
        ("2023. Title one. In ACL. https://doi.org/10.18653/v1/2023.", "acl-long.1", "10.18653/v1/2023.acl-long.1"),
        ("2023. Title one. In ACL. https://doi.org/10.1145/", "3442188.3445922", "10.1145/3442188.3445922"),
    ],
)
def test_doi_wrapped_across_lines_is_kept_whole(first: str, second: str, doi: str) -> None:
    ms = _refs_ms([(72.0, f"Ann Lee. {first}"), (83.0, second)])
    [ref] = pdf_references(ms)
    assert ref.doi == doi


def test_question_mark_title() -> None:
    ms = _refs_ms(
        [(72.0, "Ann Lee and Bo Wu. 2021. What is in a name? On X. In Proc. of ACL.")]
    )
    [ref] = pdf_references(ms)
    assert ref.title == "What is in a name? On X"
    assert ref.authors == ["Ann Lee", "Bo Wu"]
    assert ref.year == 2021


def test_question_mark_before_arxiv_ends_title() -> None:
    ms = _refs_ms(
        [
            (
                72.0,
                (
                    "Ann Lee. 2024. Ai meets the classroom: When do large language models "
                    "harm learning? arXiv preprint arXiv:2409.09047."
                ),
            )
        ]
    )
    [ref] = pdf_references(ms)
    assert (
        ref.title
        == "Ai meets the classroom: When do large language models harm learning?"
    )
    assert ref.venue == "arXiv preprint arXiv:2409.09047."


def test_question_mark_before_capitalised_venue_ends_title() -> None:
    ms = _refs_ms(
        [
            (
                72.0,
                (
                    "Alexander Wei, Nika Haghtalab, and Jacob Steinhardt. 2023. Jailbroken: "
                    "How does llm safety training fail? Advances in Neural Information "
                    "Processing Systems, 36:80079\u201380110."
                ),
            )
        ]
    )
    [ref] = pdf_references(ms)
    assert ref.title == "Jailbroken: How does llm safety training fail?"
    assert ref.venue.startswith("Advances in Neural Information Processing Systems")


_CONT_ACROSS = [
    (3, 72.0, "Ann Lee and Bo Wu. 2021. Learning to rank documents with neural"),
    (
        3,
        83.0,
        "networks for retrieval. In Proceedings of the 59th Annual Meeting of the",
    ),
]


@pytest.mark.parametrize(
    "tail",
    [
        (4, 83.0, "Association for Computational Linguistics."),
        (3, 317.0, "Association for Computational Linguistics."),
    ],
    ids=["next-page", "right-column"],
)
def test_continuation_only_column_does_not_start_entry(
    tail: tuple[int, float, str],
) -> None:
    ms = _refs_ms([*_CONT_ACROSS, tail])
    [ref] = pdf_references(ms)
    assert ref.title == "Learning to rank documents with neural networks for retrieval"
    assert ref.venue.endswith(
        "Annual Meeting of the Association for Computational Linguistics."
    )


def test_right_column_entries_still_split() -> None:
    ms = _refs_ms(
        [
            (72.0, "Ann Lee. 2020. First title. In ACL."),
            (306.0, "Bo Wu and Cara Diaz. 2021. Second title. In"),
            (317.0, "Findings of EMNLP."),
            (306.0, "Dan Eck. 2022. Third title. In NAACL."),
        ]
    )
    assert [r.title for r in pdf_references(ms)] == [
        "First title",
        "Second title",
        "Third title",
    ]


def _with_x1(ms: ParsedManuscript, span_id: str, x1: float) -> ParsedManuscript:
    spans = [
        s.model_copy(update={"bbox": (*s.bbox[:2], x1, s.bbox[3])})
        if s.span_id == span_id
        else s
        for s in ms.spans
    ]
    return ms.model_copy(update={"spans": spans})


def test_left_line_overflowing_margin_keeps_right_column_entries() -> None:
    ms = _refs_ms(
        [
            (72.0, "Ann Lee. 2020. First title. In ACL."),
            (83.0, "https://example.org/an/unbreakable/url/token."),
            (72.0, "Eve Fox. 2020. Fourth title. In ACL."),
            (306.0, "Bo Wu and Cara Diaz. 2021. Second title. In"),
            (317.0, "Findings of EMNLP."),
            (306.0, "Dan Eck. 2022. Third title. In NAACL."),
        ]
    )
    ms = _with_x1(ms, "p3-b2", 296.0)  # 6 pt past the left column's right margin
    assert [r.title for r in pdf_references(ms)] == [
        "First title",
        "Fourth title",
        "Second title",
        "Third title",
    ]


def test_short_right_column_entry_does_not_shrink_column() -> None:
    ms = _refs_ms(
        [
            (72.0, "Ann Lee. 2020. First title. In ACL."),
            (83.0, "Continued venue text for the first entry."),
            (72.0, "Eve Fox. 2020. Fourth title. In ACL."),
            (306.0, "Dan Eck. 2022. Third title. In NAACL."),
            (306.0, "Bo Wu. 2021. Second title. In Findings of EMNLP."),
        ]
    )
    ms = _with_x1(ms, "p3-b4", 480.0)  # a short single-line right-column entry
    assert [r.title for r in pdf_references(ms)] == [
        "First title",
        "Fourth title",
        "Third title",
        "Second title",
    ]


def test_mostly_short_right_column_lines_keep_entries() -> None:
    ms = _refs_ms(
        [
            (72.0, "Ann Lee. 2020. First title. In ACL."),
            (83.0, "Continued venue text for the first entry."),
            (72.0, "Eve Fox. 2020. Fourth title. In ACL."),
            (306.0, "Dan Eck. 2022. Third title. In NAACL."),
            (306.0, "Bo Wu. 2021. Second title. In EMNLP."),
            (306.0, "Gil Hay. 2019. Fifth title. In Findings of the ACL."),
        ]
    )
    ms = _with_x1(_with_x1(ms, "p3-b4", 480.0), "p3-b5", 470.0)
    assert [r.title for r in pdf_references(ms)] == [
        "First title",
        "Fourth title",
        "Third title",
        "Second title",
        "Fifth title",
    ]


def test_full_width_table_cell_after_caption_keeps_right_column_split() -> None:
    ms = _refs_ms(
        [
            (3, 72.0, "Ann Lee. 2020. First title. In"),
            (3, 83.0, "Findings of ACL."),
            (4, 72.0, "Table 6: Statistics of the training dataset."),
            (
                4,
                80.0,
                "Sub-dataset DUDE SlideVQA MPDocVQA spanning the full page width",
            ),
            (4, 306.0, "Bo Wu and Cara Diaz. 2021. Second title. In"),
            (4, 317.0, "Findings of EMNLP."),
            (4, 306.0, "Dan Eck. 2022. Third title. In NAACL."),
        ]
    )
    ms = _with_x1(ms, "p4-b4", 540.0)
    refs = pdf_references(ms)
    assert [r.title for r in refs] == ["First title", "Second title", "Third title"]
    assert refs[0].raw == "Ann Lee. 2020. First title. In Findings of ACL."


def test_caption_after_last_entry_dropped() -> None:
    ms = _refs_ms(
        [
            (3, 72.0, "Ann Lee. 2020. First title. In ACL."),
            (3, 72.0, "Bo Wu. 2021. Second title. In"),
            (3, 83.0, "Findings of EMNLP."),
            (
                4,
                72.0,
                "Table 6: Statistics of the training dataset. #GQ and #PQ denote counts.",
            ),
            (4, 80.0, "Sub-dataset DUDE SlideVQA MPDocVQA"),
            (4, 80.0, "#GQ 6,943 10,615 7,992 #PQ 1,011 2 4,165"),
        ]
    )
    refs = pdf_references(ms)
    assert [r.title for r in refs] == ["First title", "Second title"]
    assert refs[1].raw == "Bo Wu. 2021. Second title. In Findings of EMNLP."


def test_numeric_style() -> None:
    ms = _refs_ms(
        [
            (
                72.0,
                '[3] A. Author and B. Author, "Deep nets for X," in Proc. ICML, 2020.',
            ),
            (
                72.0,
                "[4] C. Writer et al., \u201cAnother paper,\u201d in Proc. NeurIPS, 2019.",
            ),
        ]
    )
    refs = pdf_references(ms)
    assert len(refs) == 2
    assert refs[0].title == "Deep nets for X"
    assert refs[0].year == 2020
    assert refs[0].authors == ["A. Author", "B. Author"]
    assert refs[1].title == "Another paper"
    assert refs[1].authors_truncated is True


def test_venue_urls_stripped() -> None:
    ms = _refs_ms(
        [
            (
                72.0,
                "Ann Lee. 2020. A title. Some Report, www.example.org https://x.org/a.",
            )
        ]
    )
    [ref] = pdf_references(ms)
    assert "www" not in ref.venue and "http" not in ref.venue


def test_unparseable_entry_has_empty_title() -> None:
    ms = _refs_ms([(72.0, "Just some text without a year or quotes")])
    [ref] = pdf_references(ms)
    assert ref.title == ""
    assert ref.raw == "Just some text without a year or quotes"


def test_no_references_section_returns_none() -> None:
    ms = make_ms([("1", "1 Introduction", 1, ["Hello world."])])
    assert references_section(ms) is None
    assert pdf_references(ms) == []


def test_references_section_excludes_heading() -> None:
    ms = _refs_ms([(72.0, "Ann Lee. 2020. A title. In ACL.")])
    spans = references_section(ms)
    assert spans is not None
    assert [s.text for s in spans] == ["Ann Lee. 2020. A title. In ACL."]


def test_references_section_skips_heading_starting_with_reference_word() -> None:
    ms = make_ms(
        [
            ("5.1", "5.1 Reference-based Topic Segmentation", 4, ["We segment meetings."]),
            ("references", "References", 9, ["Ann Lee. 2020. A title. In ACL."]),
        ]
    )
    spans = references_section(ms)
    assert spans is not None
    assert [s.text for s in spans] == ["Ann Lee. 2020. A title. In ACL."]


@pytest.mark.parametrize(
    "heading", ["References.", "References*", "Bibliography.", "Bibliographie", "REFERENCES:", "Reference"]
)
def test_references_heading_may_end_in_punctuation(heading: str) -> None:
    ms = make_ms([("1", "1 Introduction", 1, ["Hello."]), ("r", heading, 9, ["Ann Lee. 2020. A title. In ACL."])])
    spans = references_section(ms)
    assert spans is not None
    assert [s.text for s in spans] == ["Ann Lee. 2020. A title. In ACL."]


@pytest.mark.parametrize("heading", ["5.1 Reference-based Topic Segmentation", "Referencing styles", "Bibliographic data"])
def test_headings_starting_with_a_reference_word_are_not_the_list(heading: str) -> None:
    assert references_section(make_ms([("5.1", heading, 4, ["We segment meetings."])])) is None


def _build_refs_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "1 Introduction", fontname="hebo", fontsize=13)
    page.insert_text(
        (72, 130),
        "We study a small problem and report it.",
        fontname="helv",
        fontsize=10,
    )
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "References", fontname="hebo", fontsize=13)
    lines = [
        (72, 130, "Ann Lee and Bo Wu. 2021. Learning to rank documents with"),
        (82, 144, "neural networks. In Proceedings of ACL."),
        (72, 164, "Cara Diaz. 2019. Parsing long sentences quickly and well."),
        (82, 178, "In Findings of EMNLP."),
        (72, 198, "Dora Eck, Felix Gray, Hana Ito, and Jan Kowal. 2022. Grounding"),
        (82, 212, "long reference entries in rendered pages of scientific papers"),
        (82, 226, "with careful normalisation. In Proceedings of the 2022 Conference"),
        (82, 240, "on Empirical Methods in Natural Language Processing, pages 1-12."),
    ]
    for x, y, text in lines:
        page.insert_text((x, y), text, fontname="helv", fontsize=10)
    doc.save(path)
    doc.close()
    return path


def test_location_on_pdf(tmp_path: Path) -> None:
    pdf = _build_refs_pdf(tmp_path / "refs.pdf")
    ms = parse_manuscript(pdf, "synthetic")
    refs = pdf_references(ms, pdf)
    assert len(refs) == 3
    assert refs[0].title == "Learning to rank documents with neural networks"
    long_raw = refs[2].raw
    assert len(long_raw) > 200
    quote = pdf_refs._ground_text(long_raw)
    assert len(quote) <= 200 and long_raw.startswith(quote)
    assert long_raw[len(quote)] == " "
    [match] = ground_quotes([quote], ms, pdf_path=pdf)
    assert match.verified and match.page is not None
    assert refs[2].location == RefLocation(page=match.page, bbox=match.bbox)
    for ref in refs:
        assert ref.location is not None
        assert ref.location.page == 2
        assert ref.location.bbox is not None
        x0, y0, x1, y1 = ref.location.bbox
        assert 0 <= x0 < x1 <= 612 and 0 <= y0 < y1 <= 792


def test_and_n_others_keeps_counts_of_two_or_more() -> None:
    ms = _refs_ms(
        [
            (72.0, "Ann Lee, Bo Chen, and 15 others. 2024. A big model. arXiv preprint."),
            (72.0, "Cy Diaz et al. 2023. Another model. In ACL."),
        ]
    )
    big, other = pdf_references(ms)
    assert big.authors_truncated is True
    assert big.truncated_count == 15
    assert other.authors_truncated is True
    assert other.truncated_count is None


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Elie Bak- ouch and Ann Lee", ["Elie Bakouch", "Ann Lee"]),
        ("Ahmad Al- Dahle and Ann Lee", ["Ahmad Al-Dahle", "Ann Lee"]),
        (
            "Cristian Danescu- Niculescu-Mizil and Ann Lee",
            ["Cristian Danescu-Niculescu-Mizil", "Ann Lee"],
        ),
        ("Folawiyo Campbell- Ajala and Ann Lee", ["Folawiyo Campbell-Ajala", "Ann Lee"]),
        ("OpenAI, :, Aaron Jaech", ["OpenAI", "Aaron Jaech"]),
        ("Anna Gł \u02dbabi\u00b4nska and Ann Lee", ["Anna Gł\u02dbabi\u00b4nska", "Ann Lee"]),
    ],
)
def test_author_name_cleanup(line: str, expected: list[str]) -> None:
    ms = _refs_ms([(72.0, f"{line}. 2023. A title here. In Proc. of ACL.")])
    [ref] = pdf_references(ms)
    assert ref.authors == expected


def test_bare_and_others_truncates_without_count() -> None:
    ms = _refs_ms([(72.0, "Ann Lee, Bo Chen, and others. 2024. A big model. In ACL.")])
    [ref] = pdf_references(ms)
    assert ref.authors == ["Ann Lee", "Bo Chen"]
    assert ref.authors_truncated is True
    assert ref.truncated_count is None


def test_exclamation_title_before_arxiv() -> None:
    ms = _refs_ms(
        [
            (
                72.0,
                (
                    "Raymond Li and Ann Lee. 2023. Starcoder: may the source be with you! "
                    "arXiv preprint arXiv:2305.06161."
                ),
            )
        ]
    )
    [ref] = pdf_references(ms)
    assert ref.title == "Starcoder: may the source be with you!"


def test_title_ends_before_ieee_year_venue() -> None:
    ms = _refs_ms(
        [
            (
                72.0,
                (
                    "Ann Lee and Bo Wu. 2022. masked autoencoders are scalable learners. "
                    "2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition, "
                    "pages 1-10."
                ),
            )
        ]
    )
    [ref] = pdf_references(ms)
    assert ref.title == "masked autoencoders are scalable learners"


def test_title_ends_before_venue_starting_with_accented_capital() -> None:
    line = (
        "Camilo Andrés Bonilla Carvajal. 2025. Interlinear translations reduce cognitive "
        "load on efl vocabulary acquisition. Íkala, Revista de Lenguaje y Cultura, 30(1)."
    )
    [ref] = pdf_references(_refs_ms([(72.0, line)]))
    assert ref.title == "Interlinear translations reduce cognitive load on efl vocabulary acquisition"
    assert ref.venue == "Íkala, Revista de Lenguaje y Cultura, 30(1)."


def test_and_alia_truncates() -> None:
    ms = _refs_ms([(72.0, "DeepSeek-AI and alia. 2025. Deepseek-r1: a model. In ACL.")])
    [ref] = pdf_references(ms)
    assert ref.authors == ["DeepSeek-AI"]
    assert ref.authors_truncated is True


@pytest.mark.parametrize(
    ("line", "title", "venue"),
    [
        (
            "G. Mesnil, Xiaodong He, L. Deng, and Y. Bengio. 2013. Investigation of "
            "recurrent-neural-network architectures and learning methods for spoken "
            "language understanding. pages 3771–3775.",
            "Investigation of recurrent-neural-network architectures and learning "
            "methods for spoken language understanding",
            "pages 3771–3775.",
        ),
        (
            "Yunchao Liu, Yu Wang, and Tyler Derr. 2022. Interpretable chirality-aware "
            "graph neural network for quantitative structure activity relationship "
            "modeling in drug discovery. bioRxiv, pages 2022–08.",
            "Interpretable chirality-aware graph neural network for quantitative "
            "structure activity relationship modeling in drug discovery",
            "bioRxiv, pages 2022–08.",
        ),
    ],
)
def test_title_ends_before_lowercase_venue_details(
    line: str, title: str, venue: str
) -> None:
    [ref] = pdf_references(_refs_ms([(72.0, line)]))
    assert ref.title == title
    assert ref.venue == venue


def _with_bbox(ms: ParsedManuscript, span_id: str, bbox: BBox) -> ParsedManuscript:
    spans = [
        s.model_copy(update={"bbox": bbox}) if s.span_id == span_id else s
        for s in ms.spans
    ]
    return ms.model_copy(update={"spans": spans})


def test_page_footer_numbers_dropped_from_entry() -> None:
    ms = _refs_ms(
        [
            (72.0, "Ann Lee. 2020. First title. In ACL."),
            (306.0, "Xiang Lisa Li, Ari Holtzman, Daniel Fried, Percy Liang,"),
            (317.0, "and Mike Lewis. 2023. Contrastive decoding:"),
            (72.0, "9"),
            (72.0, "20132"),
            (4, 317.0, "Open-ended text generation as optimization. In ACL."),
        ]
    )
    # Page number and a centred footer number, both across the column gutter.
    ms = _with_bbox(ms, "p3-b4", (295.0, 793.0, 300.0, 806.0))
    ms = _with_bbox(ms, "p3-b5", (285.0, 781.0, 312.0, 794.0))
    refs = pdf_references(ms)
    assert [r.title for r in refs] == [
        "First title",
        "Contrastive decoding: Open-ended text generation as optimization",
    ]


def test_merged_footer_number_span_dropped_from_entry() -> None:
    ms = _refs_ms(
        [
            (72.0, "Ann Lee. 2020. First title. In ACL."),
            (306.0, "Xiang Lisa Li and Mike Lewis. 2023. Contrastive decoding:"),
            (72.0, "9 20132"),
            (4, 317.0, "Open-ended text generation as optimization. In ACL."),
        ]
    )
    ms = _with_bbox(ms, "p3-b3", (285.0, 781.0, 312.0, 806.0))
    refs = pdf_references(ms)
    assert refs[1].title == (
        "Contrastive decoding: Open-ended text generation as optimization"
    )
