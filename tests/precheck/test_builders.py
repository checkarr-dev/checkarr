from arrcheck.precheck.pdf_facts import LinkFact, PdfFacts
from arrcheck.schemas import ParsedManuscript

from tests.precheck.builders import make_facts, make_ms


def test_make_ms_builds_sections_and_stacked_spans() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["My Title", "Author Line"]),
            ("1", "Introduction", 1, ["Intro body."]),
            ("1.1", "Motivation", 2, ["Motivation body."]),
            ("limitations", "Limitations", 8, ["Our method has limits."]),
        ]
    )
    assert isinstance(ms, ParsedManuscript)
    assert ms.paper_id == "synthetic"
    assert ms.num_pages == 8
    assert ms.source_hash == "0" * 64
    assert [s.section_id for s in ms.sections] == ["front", "1", "1.1", "limitations"]
    assert [s.level for s in ms.sections] == [0, 1, 2, 1]
    assert [sp.reading_order for sp in ms.spans] == [0, 1, 2, 3, 4]
    assert [sp.page for sp in ms.spans] == [1, 1, 1, 2, 8]
    # Page-1 spans stack downward in the left column without overlapping.
    p1_spans = [sp for sp in ms.spans if sp.page == 1]
    assert len(p1_spans) == 3
    for earlier, later in zip(p1_spans, p1_spans[1:]):
        assert earlier.bbox[3] <= later.bbox[1]
        assert earlier.bbox[2] - earlier.bbox[0] < 300.0

    ms_custom = make_ms([("1", "Intro", 1, ["Hi"])], num_pages=5, paper_id="p-custom")
    assert ms_custom.num_pages == 5
    assert ms_custom.paper_id == "p-custom"


def test_make_facts_defaults_and_overrides() -> None:
    default_facts = make_facts()
    assert isinstance(default_facts, PdfFacts)
    assert default_facts.num_pages == 1
    assert default_facts.page_rects == [(0.0, 0.0, 612.0, 792.0)]
    assert default_facts.metadata == {}
    assert default_facts.runs == []
    assert default_facts.links == []
    assert default_facts.annotations == []
    assert default_facts.image_rects == []
    assert default_facts.filled_rects == []

    link = LinkFact(page=2, bbox=(72.0, 72.0, 150.0, 90.0), uri="https://example.com")
    custom = make_facts(3, metadata={"author": "Jane Doe"}, links=[link])
    assert custom.num_pages == 3
    assert len(custom.page_rects) == 3
    assert custom.metadata == {"author": "Jane Doe"}
    assert custom.links == [link]
