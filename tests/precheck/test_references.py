from __future__ import annotations

from typing import Any

from arrcheck.precheck.checks import CheckInput, RefsInput
from arrcheck.precheck.checks.references import check_references
from arrcheck.precheck.report import Severity
from arrcheck.refs.model import (
    CitedRef,
    DiffStatus,
    FieldDiff,
    ReferenceResult,
    RefLocation,
    RefStatus,
    SourceRecord,
)

LOC = RefLocation(page=9, bbox=(10.0, 20.0, 300.0, 40.0))


def _inp(refs: RefsInput | None) -> CheckInput:
    none: Any = None
    return CheckInput(
        ms=none,
        facts=none,
        declarations=None,
        form=none,
        page_limit=8,
        authors=[],
        references=refs,
    )


def _ref(key: str, *, located: bool = True, origin: str = "bib") -> CitedRef:
    return CitedRef(
        key=key,
        origin=origin,  # type: ignore[arg-type]
        title=f"Title {key}",
        raw=f"Raw entry text for {key} " * 10,
        location=LOC if located else None,
    )


def _result(key: str, status: RefStatus, **kw: Any) -> ReferenceResult:
    located = kw.pop("located", True)
    origin = kw.pop("origin", "bib")
    return ReferenceResult(
        ref=_ref(key, located=located, origin=origin), status=status, **kw
    )


def _five() -> list[ReferenceResult]:
    return [
        _result("a", RefStatus.MATCH),
        _result(
            "b",
            RefStatus.PARTIAL_MINOR,
            diffs=[
                FieldDiff(field="title", status=DiffStatus.match),
                FieldDiff(
                    field="authors",
                    status=DiffStatus.minor,
                    note="author 1 is 'Smith', record 'Smyth'",
                ),
            ],
        ),
        _result(
            "c",
            RefStatus.PARTIAL_MAJOR,
            diffs=[
                FieldDiff(
                    field="authors",
                    status=DiffStatus.major,
                    note="author 2 is 'X', record 'Y'",
                ),
                FieldDiff(
                    field="title", status=DiffStatus.minor, note="word removed: 'deep'"
                ),
                FieldDiff(field="venue", status=DiffStatus.unchecked, note="skip me"),
            ],
        ),
        _result(
            "pdf:4",
            RefStatus.NOT_FOUND,
            origin="pdf",
            sources_queried=["semantic_scholar", "dblp"],
            closest=SourceRecord(
                source="dblp", identifier="x", title="Something Close", year=2018
            ),
        ),
        _result("e", RefStatus.UNVERIFIABLE, note="no title"),
    ]


def test_not_checked_without_refs() -> None:
    (f,) = check_references(_inp(None))
    assert f.check_id == "not_checked.citations"
    assert f.severity is Severity.NOT_CHECKED
    assert f.title == "Citation existence"
    assert f.detail == (
        "Not checked; rerun with --check-refs (sends reference titles and DOIs/arXiv"
        " IDs to arXiv, Semantic Scholar, DBLP and Crossref; the first author's"
        " surname to DBLP for ambiguous titles and, with up to four title words, to"
        " arXiv for references not found; and opens the links of web pages, models"
        " and software not found, whose sites (and the sites they redirect to)"
        " see your IP address)."
    )


def test_one_check_per_problem_reference() -> None:
    out = check_references(_inp(RefsInput(results=_five(), not_cited=[])))
    by_id = {f.check_id: f for f in out}
    assert [f.severity for f in out].count(Severity.CHECK) == 3
    assert [f.severity for f in out].count(Severity.OK) == 1
    assert [f.severity for f in out].count(Severity.NOT_CHECKED) == 1
    assert (
        by_id["refs.partial_minor"].title
        == "Reference b: partial match (minor differences)"
    )
    assert by_id["refs.partial_minor"].detail == (
        "authors: author 1 is 'Smith', record 'Smyth'"
    )
    assert (
        by_id["refs.partial_major"].title
        == "Reference c: partial match (major differences)"
    )
    assert by_id["refs.partial_major"].detail == (
        "authors: author 2 is 'X', record 'Y'; title: word removed: 'deep'"
    )
    nf = by_id["refs.not_found"]
    assert nf.title == "Reference [4]: not found"
    assert nf.detail == (
        "Not found in semantic_scholar, dblp. Closest record: 'Something Close' (dblp, 2018)."
    )
    assert nf.locations[0].page == 9 and nf.locations[0].bbox == LOC.bbox
    assert nf.locations[0].quote is not None and len(nf.locations[0].quote) == 80
    assert by_id["refs.match"].detail == "1 references match"
    assert "e: no title" in by_id["refs.unverifiable"].detail
    assert all(f.rule_url is None for f in out)


def _minor(key: str, *fields: str) -> ReferenceResult:
    return _result(
        key,
        RefStatus.PARTIAL_MINOR,
        diffs=[FieldDiff(field="title", status=DiffStatus.match)]
        + [FieldDiff(field=f, status=DiffStatus.minor, note="x") for f in fields],
    )


def test_minor_venue_year_only_gives_no_check() -> None:
    results = [
        _minor("vy", "venue", "year"),
        _minor("v", "venue"),
        _minor("au", "authors", "year"),
        _minor("ti", "title"),
    ]
    out = check_references(_inp(RefsInput(results=results, not_cited=[])))
    titles = [f.title for f in out if f.severity is Severity.CHECK]
    assert titles == [
        "Reference au: partial match (minor differences)",
        "Reference ti: partial match (minor differences)",
    ]


def test_never_blocking() -> None:
    out = check_references(_inp(RefsInput(results=_five(), not_cited=[_ref("z")])))
    assert all(f.severity is not Severity.BLOCKING for f in out)


def test_unlocated_detail_says_why() -> None:
    res = _result(
        "u",
        RefStatus.PARTIAL_MINOR,
        located=False,
        diffs=[FieldDiff(field="authors", status=DiffStatus.minor, note="off by one")],
    )
    (f,) = check_references(_inp(RefsInput(results=[res], not_cited=[])))
    assert f.locations == []
    assert "not located in the PDF reference list" in f.detail


def test_not_cited_listed() -> None:
    out = check_references(
        _inp(
            RefsInput(
                results=_five(), not_cited=[_ref("k1", located=False), _ref("k2")]
            )
        )
    )
    (f,) = [f for f in out if f.check_id == "refs.not_cited"]
    assert f.severity is Severity.NOT_CHECKED
    assert "k1" in f.detail and "k2" in f.detail


def test_unchecked_links_are_check_findings() -> None:
    note = "not a paper: the entry links to https://x.org/m; the link could not be checked (HTTP 403)"
    web = [
        _result("pdf:7", RefStatus.NOT_A_PAPER, origin="pdf", note=note, link="unchecked"),
        _result("pdf:8", RefStatus.NOT_A_PAPER, origin="pdf", located=False, note=note, link="unchecked"),
    ]
    out = check_references(_inp(RefsInput(results=[*_five(), *web], not_cited=[])))
    found = [f for f in out if f.check_id == "refs.link_unchecked"]
    assert [f.title for f in found] == [
        "Reference [7]: link could not be checked",
        "Reference [8]: link could not be checked",
    ]
    assert all(f.severity is Severity.CHECK for f in found)
    assert "links to https://x.org/m; the link could not be checked (HTTP 403)" in found[0].detail
    assert len(found[0].locations) == 1
    assert "not located in the PDF reference list" in found[1].detail
    assert not any(f.check_id == "refs.not_a_paper" for f in out)


def test_non_papers_grouped_as_not_checked() -> None:
    web = [
        _result("pdf:3", RefStatus.NOT_A_PAPER, origin="pdf", note="not a paper: the entry gives an access date"),
        _result("pdf:7", RefStatus.NOT_A_PAPER, origin="pdf", note="not a paper: the entry links to https://suno.com"),
    ]
    out = check_references(_inp(RefsInput(results=[*_five(), *web], not_cited=[])))
    assert not any(f.check_id == "refs.not_found" and "pdf:" in f.title for f in out)
    (f,) = [f for f in out if f.check_id == "refs.not_a_paper"]
    assert f.severity is Severity.NOT_CHECKED
    assert f.detail.startswith("2 references cite a web page, model or software")
    assert "[3] Title pdf:3 (gives an access date)" in f.detail
    assert "[7] Title pdf:7 (links to https://suno.com)" in f.detail
    assert len(f.locations) == 2


def test_not_cited_capped_at_fifty_keys() -> None:
    keys = [f"k{i:03d}" for i in range(120)]
    out = check_references(
        _inp(RefsInput(results=_five(), not_cited=[_ref(k) for k in keys]))
    )
    (f,) = [f for f in out if f.check_id == "refs.not_cited"]
    assert "120" in f.detail
    assert "k049" in f.detail and "k050" not in f.detail
    assert "and 70 more" in f.detail


def test_detail_names_author_position() -> None:
    out = check_references(_inp(RefsInput(results=_five(), not_cited=[])))
    (f,) = [f for f in out if f.check_id == "refs.partial_major"]
    assert "author 2" in f.detail


def test_source_failure_reason_listed() -> None:
    res = _result(
        "s",
        RefStatus.UNVERIFIABLE,
        located=False,
        source_errors={"dblp": "timeout", "crossref": "network"},
    )
    (f,) = check_references(_inp(RefsInput(results=[res], not_cited=[])))
    assert f.detail == (
        "s: sources failed: dblp (timeout), crossref (network) "
        "(not located in the PDF reference list)"
    )
    assert f.locations == []


def test_not_found_closest_without_year() -> None:
    res = _result(
        "n",
        RefStatus.NOT_FOUND,
        sources_queried=["dblp"],
        closest=SourceRecord(source="dblp", identifier="x", title="Close", year=None),
    )
    (f,) = check_references(_inp(RefsInput(results=[res], not_cited=[])))
    assert f.detail == "Not found in dblp. Closest record: 'Close' (dblp)."


def test_not_found_leaves_out_failed_sources() -> None:
    res = _result(
        "n",
        RefStatus.NOT_FOUND,
        sources_queried=["semantic_scholar", "crossref", "arxiv", "dblp"],
        source_errors={"dblp": "blocked: dblp.org: HTTP 202 bot-check page"},
    )
    (f,) = check_references(_inp(RefsInput(results=[res], not_cited=[])))
    assert f.detail.startswith(
        "Not found in semantic_scholar, crossref, arxiv (dblp failed: blocked)."
    )


def test_no_references_found() -> None:
    (f,) = check_references(_inp(RefsInput(results=[], not_cited=[])))
    assert f.check_id == "refs.unverifiable"
    assert f.severity is Severity.NOT_CHECKED
    assert f.detail == "No reference list was found in the PDF."


def test_no_reference_list_says_bib_not_looked_up() -> None:
    (f,) = check_references(
        _inp(RefsInput(results=[], not_cited=[_ref("a"), _ref("b")]))
    )
    assert f.check_id == "refs.unverifiable"
    assert f.severity is Severity.NOT_CHECKED
    assert f.detail == (
        "No reference list was found in the PDF. The 2 .bib entries were not looked"
        " up: none can be confirmed as cited."
    )


def test_lookup_error_reported() -> None:
    (f,) = check_references(
        _inp(RefsInput(results=[], not_cited=[], error="RuntimeError: boom"))
    )
    assert f.check_id == "error.references"
    assert f.severity is Severity.NOT_CHECKED
    assert f.detail == "The reference lookup could not run: RuntimeError: boom"


def test_not_found_web_reference_says_why() -> None:
    result = _result(
        "pdf:5",
        RefStatus.NOT_FOUND,
        origin="pdf",
        sources_queried=["semantic_scholar", "dblp"],
        note="Its link https://smith-lab.github.io/moe is dead (no such host).",
    )
    (f,) = [
        f
        for f in check_references(_inp(RefsInput(results=[result], not_cited=[])))
        if f.check_id == "refs.not_found"
    ]
    assert f.detail == (
        "Not found in semantic_scholar, dblp. Its link https://smith-lab.github.io/moe"
        " is dead (no such host)."
    )
