"""Tests for reference verification orchestration."""

from __future__ import annotations

import httpx
import pytest

from arrcheck.refs.links import LinkCheck, LinkChecker
from arrcheck.refs.model import (
    CitedRef,
    DiffKind,
    DiffStatus,
    RefLocation,
    RefStatus,
    SentQuery,
    SourceName,
    SourceRecord,
    TitleLevel,
)
from arrcheck.refs.sources.base import SourceError
from arrcheck.refs.verify import pair_bib_with_pdf, verify_references
from tests.refs.fakes import FakeSource

TITLE = "Attention Is All You Need"
AUTHORS = ["Ashish Vaswani", "Noam Shazeer"]
DOWN = SourceError("network", "down")


def rec(
    source: SourceName,
    title: str = TITLE,
    *,
    authors: list[str] | None = None,
    year: int | None = 2017,
    venue: str = "Advances in Neural Information Processing Systems",
    doi: str = "",
    arxiv_id: str = "",
    identifier: str = "",
) -> SourceRecord:
    return SourceRecord(
        source=source,
        identifier=identifier or f"{source}:{title}",
        title=title,
        authors=AUTHORS if authors is None else authors,
        year=year,
        venue=venue,
        doi=doi,
        arxiv_id=arxiv_id,
    )


def ref(
    title: str = TITLE,
    *,
    key: str = "vaswani2017",
    authors: list[str] | None = None,
    year: int | None = 2017,
    venue: str = "NeurIPS",
    doi: str = "",
    arxiv_id: str = "",
    origin: str = "bib",
    raw: str = "",
    location: RefLocation | None = None,
) -> CitedRef:
    return CitedRef(
        key=key,
        origin=origin,  # type: ignore[arg-type]
        title=title,
        authors=AUTHORS if authors is None else authors,
        year=year,
        venue=venue,
        doi=doi,
        arxiv_id=arxiv_id,
        raw=raw,
        location=location,
    )


def fakes(
    *,
    s2: dict | None = None,
    dblp: dict | None = None,
    crossref: dict | None = None,
    arxiv: dict | None = None,
) -> tuple[FakeSource, FakeSource, FakeSource, FakeSource]:
    """Sources in default order; each dict holds FakeSource keyword arguments."""
    return (
        FakeSource("semantic_scholar", handles={"doi", "arxiv"}, **(s2 or {})),
        FakeSource("dblp", **(dblp or {})),
        FakeSource("crossref", handles={"doi"}, **(crossref or {})),
        FakeSource("arxiv", handles={"arxiv"}, **(arxiv or {})),
    )


def diff(result, field: str):
    return next(d for d in result.diffs if d.field == field)


def test_match_end_to_end() -> None:
    found = rec("semantic_scholar")
    srcs = fakes(s2={"by_title_map": {TITLE: [found]}})
    outcome = verify_references([ref()], srcs)
    (result,) = outcome.results
    assert result.status is RefStatus.MATCH
    assert result.title_level is TitleLevel.L0
    assert result.versions == [found]
    assert result.closest is None
    assert result.sources_queried == ["semantic_scholar", "dblp"]
    assert result.source_errors == {}
    assert [d.field for d in result.diffs] == ["title", "authors", "year", "venue"]
    assert all(d.status is DiffStatus.match for d in result.diffs)
    expected = [
        SentQuery(source="semantic_scholar", kind="title", query=TITLE),
        SentQuery(source="dblp", kind="title", query=TITLE),
    ]
    assert result.sent == expected
    assert outcome.sent == expected
    assert outcome.requests == 2


def test_partial_minor_misspelled_author() -> None:
    srcs = fakes(s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}})
    cited = ref(authors=["Ashish Vaswany", "Noam Shazeer"])
    (result,) = verify_references([cited], srcs).results
    assert result.status is RefStatus.PARTIAL_MINOR
    authors = diff(result, "authors")
    assert authors.status is DiffStatus.minor
    assert [i.kind for i in authors.items] == [DiffKind.spelling]


def test_partial_major_dropped_author() -> None:
    srcs = fakes(s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}})
    (result,) = verify_references([ref(authors=["Ashish Vaswani"])], srcs).results
    assert result.status is RefStatus.PARTIAL_MAJOR
    authors = diff(result, "authors")
    assert authors.status is DiffStatus.major
    assert [i.kind for i in authors.items] == [DiffKind.missing_from_citation]


def test_authors_least_severe_across_versions() -> None:
    # The DBLP version lists only the first author, the S2 one both: match wins.
    s2 = rec("semantic_scholar")
    db = rec("dblp", authors=["Ashish Vaswani"])
    srcs = fakes(
        s2={"by_title_map": {TITLE: [s2]}}, dblp={"by_title_map": {TITLE: [db]}}
    )
    (result,) = verify_references([ref()], srcs).results
    assert result.versions == [s2, db]
    assert diff(result, "authors").status is DiffStatus.match
    assert result.status is RefStatus.MATCH


def test_major_difference_searches_fallback_for_other_versions() -> None:
    # S2 lists two wrong co-authors; Crossref has the work as cited. The
    # Crossref record shares too few authors with the S2 one to be grouped
    # with it, but it matches the citation's title and authors.
    s2 = rec("semantic_scholar", authors=["Ashish Vaswani", "Edward Berman", "Ann Other"])
    cr = rec("crossref")
    srcs = fakes(
        s2={"by_title_map": {TITLE: [s2]}}, crossref={"by_title_map": {TITLE: [cr]}}
    )
    (result,) = verify_references([ref()], srcs).results
    assert srcs[2].title_calls == [(TITLE, None)]
    assert result.versions == [s2, cr]
    assert diff(result, "authors").status is DiffStatus.match
    assert result.status is RefStatus.MATCH


def test_same_title_record_by_other_authors_is_not_a_version() -> None:
    s2 = rec("semantic_scholar", authors=["Ashish Vaswani"])
    other = rec("crossref", authors=["John Doe", "Jane Roe"])
    srcs = fakes(
        s2={"by_title_map": {TITLE: [s2]}}, crossref={"by_title_map": {TITLE: [other]}}
    )
    (result,) = verify_references([ref()], srcs).results
    assert result.versions == [s2]
    assert diff(result, "authors").status is DiffStatus.major


ARXIV_ID = "2203.11171"


def test_earlier_arxiv_version_lists_the_cited_authors() -> None:
    # The current version added a co-author; v1 lists the authors as cited.
    latest = rec("semantic_scholar", authors=[*AUTHORS, "Ed Chi"], arxiv_id=ARXIV_ID)
    v1 = rec("arxiv", arxiv_id=ARXIV_ID, identifier=f"{ARXIV_ID}v1")
    srcs = fakes(
        s2={"by_title_map": {TITLE: [latest]}},
        arxiv={"arxiv_versions": {ARXIV_ID: [v1]}},
    )
    (result,) = verify_references([ref()], srcs).results
    assert srcs[3].older_calls == [[ARXIV_ID]]
    assert result.versions == [latest, v1]
    assert diff(result, "authors").status is DiffStatus.match
    assert result.status is RefStatus.MATCH
    assert SentQuery(source="arxiv", kind="id", query=ARXIV_ID) in result.sent


def test_earlier_arxiv_version_has_the_cited_title() -> None:
    cited_title = "Self-Consistency Improves Chain of Thought Reasoning in Language Models"
    latest = rec(
        "semantic_scholar", "Self-Consistency Improves Reasoning", arxiv_id=ARXIV_ID
    )
    v1 = rec("arxiv", cited_title, arxiv_id=ARXIV_ID, identifier=f"{ARXIV_ID}v1")
    srcs = fakes(
        s2={"by_title_map": {cited_title: [latest]}},
        arxiv={"arxiv_versions": {ARXIV_ID: [v1]}},
    )
    (result,) = verify_references([ref(cited_title)], srcs).results
    assert diff(result, "title").status is DiffStatus.match
    assert result.title_level is TitleLevel.L0
    assert result.status is RefStatus.MATCH


def test_retitled_arxiv_paper_found_by_author_and_words() -> None:
    # arXiv v2 renamed the paper; nothing finds the cited (v1) title.
    cited_title = "Attention is naturally sparse with gaussian distributed input"
    authors = ["Yichuan Deng", "Zhao Song", "Chiwun Yang"]
    current = rec("arxiv", "Unmasking Transformers", authors=authors, year=2024, arxiv_id="2404.02690")
    v1 = current.model_copy(update={"title": cited_title, "identifier": "2404.02690v1"})
    srcs = fakes(
        arxiv={
            "author_words_map": {(cited_title, "deng"): [current]},
            "arxiv_versions": {"2404.02690": [v1]},
        }
    )
    (result,) = verify_references([ref(cited_title, authors=authors, year=2024, venue="")], srcs).results
    assert result.status is RefStatus.MATCH
    assert result.versions == [v1, current]
    assert srcs[3].author_calls == [(cited_title, "deng")]


def test_retitled_search_ignores_other_authors_and_found_references() -> None:
    cited_title = "Attention is naturally sparse with gaussian distributed input"
    other = rec("arxiv", "Gaussian Topology", authors=["Wei Deng"], year=2024, arxiv_id="2506.23420")
    srcs = fakes(
        arxiv={
            "author_words_map": {(cited_title, "deng"): [other]},
            "arxiv_versions": {},
        }
    )
    (result,) = verify_references(
        [ref(cited_title, authors=["Yichuan Deng", "Zhao Song"], year=2024, venue="")], srcs
    ).results
    assert result.status is RefStatus.NOT_FOUND
    assert srcs[3].older_calls == []

    srcs = fakes(
        s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}},
        arxiv={"author_words_map": {}, "arxiv_versions": {}},
    )
    verify_references([ref()], srcs)
    assert srcs[3].author_calls == []


def test_earlier_arxiv_versions_only_for_major_title_or_authors_with_an_id() -> None:
    v1 = rec("arxiv", arxiv_id=ARXIV_ID, identifier=f"{ARXIV_ID}v1")
    for found, cited in [
        (rec("semantic_scholar", arxiv_id=ARXIV_ID), ref()),  # match
        (rec("semantic_scholar", arxiv_id=ARXIV_ID), ref(year=2010)),  # year only
        (rec("semantic_scholar", authors=[*AUTHORS, "Ed Chi"]), ref()),  # no ID
    ]:
        srcs = fakes(
            s2={"by_title_map": {TITLE: [found]}},
            arxiv={"arxiv_versions": {ARXIV_ID: [v1]}},
        )
        verify_references([cited], srcs)
        assert srcs[3].older_calls == []


def test_failed_earlier_arxiv_lookup_keeps_the_difference() -> None:
    latest = rec("semantic_scholar", authors=[*AUTHORS, "Ed Chi"], arxiv_id=ARXIV_ID)
    srcs = fakes(
        s2={"by_title_map": {TITLE: [latest]}},
        arxiv={"arxiv_versions": {}, "older_error": DOWN},
    )
    (result,) = verify_references([ref()], srcs).results
    assert srcs[3].older_calls == [[ARXIV_ID]]
    assert result.status is RefStatus.PARTIAL_MAJOR
    assert result.source_errors == {"arxiv": "network: down"}


SHANNON = "A Mathematical Theory of Communication"


def test_same_title_prefers_a_record_sharing_a_cited_author() -> None:
    # Neither record has half the cited authors and the cited year; the one
    # by none of the cited authors must not win on source order.
    other = rec("semantic_scholar", SHANNON, authors=["J. Shin", "Sang Joon Kim"], year=1949)
    reprint = rec("dblp", SHANNON, authors=["Claude E. Shannon"], year=1963)
    srcs = fakes(
        s2={"by_title_map": {SHANNON: [other]}},
        dblp={"by_title_map": {SHANNON: [reprint]}},
    )
    cited = ref(SHANNON, authors=["Claude E Shannon", "Warren Weaver"], year=1948)
    (result,) = verify_references([cited], srcs).results
    assert result.versions[0] == reprint


def test_same_title_by_other_authors_decades_off_is_another_paper() -> None:
    other = rec("semantic_scholar", SHANNON, authors=["J. Shin", "Sang Joon Kim"], year=2006)
    cited = ref(SHANNON, authors=["Claude E Shannon"], year=1948)
    srcs = fakes(s2={"by_title_map": {SHANNON: [other]}})
    (result,) = verify_references([cited], srcs).results
    assert result.status is RefStatus.NOT_FOUND
    assert result.closest == other

    # Not accepted, so the fallback search runs and finds the cited paper.
    shannon = rec("crossref", SHANNON, authors=["C. E. Shannon"], year=1948)
    srcs = fakes(
        s2={"by_title_map": {SHANNON: [other]}},
        crossref={"by_title_map": {SHANNON: [shannon]}},
    )
    (result,) = verify_references([cited], srcs).results
    assert result.versions == [shannon]
    assert result.status is RefStatus.MATCH


def test_record_without_authors_decades_off_is_not_accepted() -> None:
    # Crossref's 2009 reprint chapter lists no authors.
    reprint = rec("crossref", SHANNON, authors=[], year=2009)
    cited = ref(SHANNON, authors=["Claude E Shannon"], year=1948)
    srcs = fakes(crossref={"by_title_map": {SHANNON: [reprint]}})
    (result,) = verify_references([cited], srcs).results
    assert result.status is RefStatus.NOT_FOUND
    assert result.closest == reprint

    # Within three years a record without authors is still accepted.
    near = rec("crossref", SHANNON, authors=[], year=1949)
    srcs = fakes(crossref={"by_title_map": {SHANNON: [near]}})
    (result,) = verify_references([cited], srcs).results
    assert result.versions == [near]


def test_unfound_web_reference_is_not_a_paper() -> None:
    raw = "Suno AI. 2024a. Suno: Ai music generation platform. https://suno.com."
    cited = ref("Suno: Ai music generation platform", authors=["Suno AI"], year=2024, venue="", origin="pdf", raw=raw)
    srcs = fakes(arxiv={"author_words_map": {}, "arxiv_versions": {}})
    (result,) = verify_references([cited], srcs).results
    assert result.status is RefStatus.NOT_A_PAPER
    # Without a link checker the link is not opened: not checked either.
    assert result.note == "not a paper: the entry links to https://suno.com; the link was not opened"
    assert result.link == "unchecked"
    assert srcs[3].author_calls == []  # no arXiv retitle search for a web page

    # A web reference that is found keeps the usual comparison.
    found = rec("semantic_scholar", "Suno: AI Music Generation Platform", authors=["Suno AI"], year=2024)
    srcs = fakes(s2={"by_title_map": {cited.title: [found]}})
    (result,) = verify_references([cited], srcs).results
    assert result.status is RefStatus.MATCH


class FakeLinks:
    """A link checker answering from a mapping of URL to verdict."""

    def __init__(self, checks: dict[str, LinkCheck]) -> None:
        self.checks = checks
        self.calls: list[tuple[str, str]] = []
        self.requests = 0
        self.sent: list[SentQuery] = []

    def check(self, url: str, title: str) -> LinkCheck:
        self.calls.append((url, title))
        query = [SentQuery(source="web", kind="url", query=url)]
        self.requests += 1
        self.sent += query
        found = self.checks[url]
        return LinkCheck(found.verdict, found.reason, query)


MOE = "Scaling laws for sparse experts"
MOE_URL = "https://smith-lab.github.io/moe"


def web_ref(raw: str = f"J. Smith. 2024. {MOE}. {MOE_URL}.") -> CitedRef:
    return ref(MOE, authors=["J. Smith"], year=2024, venue="", origin="pdf", raw=raw)


@pytest.mark.parametrize(
    ("check", "status", "note"),
    [
        (
            LinkCheck("dead", "no such host"),
            RefStatus.NOT_FOUND,
            f"Its link {MOE_URL} is dead (no such host).",
        ),
        (
            LinkCheck("unrelated", "it mentions 0 of 4 title words"),
            RefStatus.NOT_FOUND,
            (
                f"Its link {MOE_URL} shows a page that does not mention the cited"
                " title (it mentions 0 of 4 title words)."
            ),
        ),
        (
            LinkCheck("mentions_title"),
            RefStatus.NOT_A_PAPER,
            f"not a paper: the entry links to {MOE_URL}; the page mentions the title",
        ),
        (
            LinkCheck("unchecked", "HTTP 403"),
            RefStatus.NOT_A_PAPER,
            (
                f"not a paper: the entry links to {MOE_URL}; the link could not be"
                " checked (HTTP 403)"
            ),
        ),
    ],
)
def test_web_reference_link_is_opened(check: LinkCheck, status: RefStatus, note: str) -> None:
    links = FakeLinks({MOE_URL: check})
    srcs = fakes()
    outcome = verify_references([web_ref()], srcs, links=links)
    (result,) = outcome.results
    assert links.calls == [(MOE_URL, MOE)]
    assert (result.status, result.note) == (status, note)
    assert result.link == check.verdict
    web = SentQuery(source="web", kind="url", query=MOE_URL)
    assert result.sent[-1] == web
    assert outcome.sent[-1] == web
    assert outcome.requests == 1 + sum(s.requests for s in srcs)


@pytest.mark.parametrize(
    ("second", "url", "verdict"),
    [
        (LinkCheck("mentions_title"), f"{MOE_URL}/ACL", "mentions_title"),
        (LinkCheck("dead", "HTTP 404"), f"{MOE_URL}/", "unrelated"),
    ],
)
def test_a_broken_link_is_also_opened_read_the_other_way(second: LinkCheck, url: str, verdict: str) -> None:
    links = FakeLinks({f"{MOE_URL}/": LinkCheck("unrelated", "it mentions 0 of 4 title words"), f"{MOE_URL}/ACL": second})
    (result,) = verify_references([web_ref(f"J. Smith. 2024. {MOE}. {MOE_URL}/ ACL.")], fakes(), links=links).results
    assert links.calls == [(f"{MOE_URL}/", MOE), (f"{MOE_URL}/ACL", MOE)]
    assert result.link == verdict
    assert url in result.note
    assert [q.query for q in result.sent if q.source == "web"] == [f"{MOE_URL}/", f"{MOE_URL}/ACL"]


def test_malformed_link_host_does_not_stop_the_run() -> None:
    url = "https://xn--zz.com/moe"
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200)))
    links = LinkChecker(cache=None, client=client, resolve=lambda host: ["93.184.216.34"])
    (result,) = verify_references([web_ref(f"J. Smith. 2024. {MOE}. {url}.")], fakes(), links=links).results
    assert (result.status, result.link) == (RefStatus.NOT_A_PAPER, "unchecked")
    assert result.note.endswith("the link could not be checked (invalid link)")


def test_links_are_opened_only_for_web_references() -> None:
    links = FakeLinks({})
    found = rec("semantic_scholar", MOE, authors=["J. Smith"], year=2024)
    paper = ref(TITLE, origin="pdf", raw=f"A. Vaswani. 2017. {TITLE}. In NeurIPS.")
    srcs = fakes(s2={"by_title_map": {MOE: [found]}})
    results = verify_references([web_ref(), paper], srcs, links=links).results
    assert [r.status for r in results] == [RefStatus.MATCH, RefStatus.NOT_FOUND]
    assert links.calls == []

    # Without a link to open, web-page signals alone do not excuse the entry:
    # a made-up model card with an access date stays not found.
    for tail in ("Accessed: 2024-05-01.", "Blog post.", "GitHub repository."):
        dated = web_ref(f"J. Smith. 2024. {MOE}. {tail}").model_copy(update={"venue": tail})
        (result,) = verify_references([dated], fakes(), links=links).results
        assert result.status is RefStatus.NOT_FOUND
        assert "web-page signals but no link to open" in result.note
    assert links.calls == []


def test_not_found_with_closest() -> None:
    near = rec(
        "semantic_scholar", "Attention Is Not Explanation", authors=["Sarthak Jain"]
    )
    far = rec("dblp", "Graph Neural Networks", authors=["Thomas Kipf"])
    srcs = fakes(
        s2={"by_title_map": {TITLE: [near]}}, dblp={"by_title_map": {TITLE: [far]}}
    )
    (result,) = verify_references([ref()], srcs).results
    assert result.status is RefStatus.NOT_FOUND
    assert result.closest == near
    assert result.versions == []
    assert result.title_level is None
    assert result.sources_queried == ["semantic_scholar", "dblp", "crossref", "arxiv"]
    assert srcs[2].title_calls == [(TITLE, None)]
    assert srcs[3].title_calls == [(TITLE, None)]


def test_unverifiable_when_a_source_fails() -> None:
    srcs = fakes(s2={"error": DOWN})
    (result,) = verify_references([ref()], srcs).results
    assert result.status is RefStatus.UNVERIFIABLE
    assert result.source_errors == {"semantic_scholar": "network: down"}
    assert result.closest is None


def test_failed_source_does_not_hide_an_accepted_record() -> None:
    srcs = fakes(s2={"error": DOWN}, dblp={"by_title_map": {TITLE: [rec("dblp")]}})
    (result,) = verify_references([ref()], srcs).results
    assert result.status is RefStatus.MATCH
    assert result.source_errors == {"semantic_scholar": "network: down"}


def test_all_sources_down_all_unverifiable() -> None:
    down = {"error": DOWN}
    srcs = fakes(s2=down, dblp=down, crossref=down, arxiv=down)
    refs = [
        ref(key="a"),
        ref("BERT: Pre-training of Deep Bidirectional Transformers", key="b"),
        ref("Language Models are Few-Shot Learners", key="c", doi="10.5555/gpt3"),
    ]
    outcome = verify_references(refs, srcs)
    assert [r.status for r in outcome.results] == [RefStatus.UNVERIFIABLE] * 3
    for result in outcome.results:
        assert set(result.source_errors) == {
            "semantic_scholar",
            "dblp",
            "crossref",
            "arxiv",
        }
    assert diff(outcome.results[2], "doi").status is DiffStatus.unchecked


def test_no_title_unverifiable_no_requests() -> None:
    srcs = fakes()
    outcome = verify_references(
        [ref("", doi="10.5555/x", raw="[12] A. Author, Proc. of Something, 2020.")],
        srcs,
    )
    (result,) = outcome.results
    assert result.status is RefStatus.UNVERIFIABLE
    assert result.note == "no title"
    assert result.sources_queried == []
    assert outcome.requests == 0
    assert outcome.sent == []
    assert all(not s.title_calls and not s.id_calls for s in srcs)


def test_doi_resolves_to_other_work() -> None:
    cited_title = "Few-Shot Learning for Semantic Parsing"
    other = rec(
        "semantic_scholar",
        "Zero-Shot Learning for Semantic Parsing",
        authors=["Jane Doe"],
        doi="10.5555/abc",
    )
    right = rec("semantic_scholar", cited_title, doi="10.5555/right")
    srcs = fakes(
        s2={"ids": {"doi:10.5555/abc": other}, "by_title_map": {cited_title: [right]}}
    )
    (result,) = verify_references([ref(cited_title, doi="10.5555/abc")], srcs).results
    assert result.status is RefStatus.PARTIAL_MAJOR
    assert result.versions == [right]
    assert result.title_level is TitleLevel.L0
    doi = diff(result, "doi")
    assert doi.status is DiffStatus.major
    assert (
        doi.note
        == "resolves to a different work: 'Zero-Shot Learning for Semantic Parsing'"
    )
    assert diff(result, "title").status is DiffStatus.match


def test_altered_title_accepted_by_doi() -> None:
    cited_title = "Few-Shot Learning for Semantic Parsing"
    found = rec(
        "semantic_scholar",
        "Zero-Shot Learning for Semantic Parsing",
        authors=["Jane Doe"],
        doi="10.5555/abc",
    )
    srcs = fakes(s2={"ids": {"doi:10.5555/abc": found}})
    (result,) = verify_references([ref(cited_title, doi="10.5555/abc")], srcs).results
    assert result.status is RefStatus.PARTIAL_MAJOR
    assert result.title_level is TitleLevel.L5
    assert result.versions == [found]
    assert diff(result, "title").status is DiffStatus.major
    assert diff(result, "doi").status is DiffStatus.match


def test_altered_title_accepted_by_authors_year() -> None:
    found = rec("semantic_scholar", "Attention Is Everything You Need", year=2018)
    srcs = fakes(s2={"by_title_map": {TITLE: [found]}})
    (result,) = verify_references([ref()], srcs).results
    assert result.status is RefStatus.PARTIAL_MAJOR
    assert result.title_level is TitleLevel.L5
    assert result.versions == [found]
    assert diff(result, "title").status is DiffStatus.major
    assert diff(result, "year").status is DiffStatus.minor


def test_short_title_not_accepted_for_longer_paper_by_authors_year() -> None:
    # "Flux.1" (a web page) against the team's FLUX.1 Kontext paper.
    authors = ["Dominik Lorenz Andreas Blattmann", "Axel Sauer"]
    found = rec(
        "arxiv",
        "FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space",
        authors=["Andreas Blattmann", "Axel Sauer", "Dominik Lorenz"],
        year=2025,
    )
    srcs = fakes(arxiv={"by_title_map": {"Flux.1": [found]}})
    (result,) = verify_references([ref("Flux.1", authors=authors, year=2024, venue="")], srcs).results
    assert result.status is RefStatus.NOT_FOUND
    assert result.closest == found


def test_l5_rejected_without_identity_confirmation() -> None:
    found = rec("semantic_scholar", "Attention Is Everything You Need", year=2010)
    srcs = fakes(s2={"by_title_map": {TITLE: [found]}})
    (result,) = verify_references([ref()], srcs).results
    assert result.status is RefStatus.NOT_FOUND
    assert result.closest == found


def test_missing_doi_major() -> None:
    srcs = fakes(
        s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}},
        crossref={"crossref_prefixes": {"10.9999"}},
    )
    (result,) = verify_references([ref(doi="10.9999/missing")], srcs).results
    assert result.status is RefStatus.PARTIAL_MAJOR
    doi = diff(result, "doi")
    assert doi.status is DiffStatus.major
    assert doi.note == "does not exist"
    assert (
        SentQuery(source="semantic_scholar", kind="id", query="10.9999/missing")
        in result.sent
    )
    assert (
        SentQuery(source="crossref", kind="id", query="10.9999/missing") in result.sent
    )
    assert (
        SentQuery(source="crossref", kind="id", query="prefix:10.9999") in result.sent
    )


FABRICATED = "Quantum Gradient Folding for Multilingual Sarcasm Detection"
UNREGISTERED = "DOI not registered with Crossref; existence not checked"


def test_doi_prefix_registered_missing_major() -> None:
    srcs = fakes(crossref={"crossref_prefixes": {"10.18653"}})
    cited = ref(FABRICATED, doi="10.18653/v1/2099.fake-1")
    (result,) = verify_references([cited], srcs).results
    assert result.status is RefStatus.NOT_FOUND
    doi = diff(result, "doi")
    assert doi.status is DiffStatus.major
    assert doi.note == "does not exist"
    assert srcs[2].prefix_calls == ["10.18653"]


def test_datacite_doi_prefix_unregistered_unchecked() -> None:
    srcs = fakes(crossref={"crossref_prefixes": {"10.18653"}})
    cited = ref(FABRICATED, doi="10.5281/zenodo.1234567")
    (result,) = verify_references([cited], srcs).results
    assert result.status is RefStatus.NOT_FOUND
    doi = diff(result, "doi")
    assert doi.status is DiffStatus.unchecked
    assert doi.note == UNREGISTERED
    assert srcs[2].prefix_calls == ["10.5281"]

    # Without a Crossref source nothing tells missing from unregistered.
    s2, dblp, _, arxiv = fakes()
    (result,) = verify_references([cited], [s2, dblp, arxiv]).results
    assert diff(result, "doi").status is DiffStatus.unchecked
    assert diff(result, "doi").note == "could not be checked"


def test_failed_prefix_check_leaves_doi_unchecked() -> None:
    srcs = fakes(
        crossref={
            "crossref_prefixes": {"10.18653"},
            "prefix_error": SourceError("timeout", "boom"),
        }
    )
    cited = ref(FABRICATED, doi="10.18653/v1/2099.fake-1")
    (result,) = verify_references([cited], srcs).results
    assert srcs[2].prefix_calls == ["10.18653"]
    assert diff(result, "doi").status is DiffStatus.unchecked
    assert diff(result, "doi").note == "could not be checked"
    assert result.status is RefStatus.UNVERIFIABLE
    assert result.source_errors == {"crossref": "timeout: boom"}


def test_prefix_not_checked_when_doi_resolves() -> None:
    found = rec("semantic_scholar", doi="10.18653/v1/x")
    srcs = fakes(
        s2={"ids": {"doi:10.18653/v1/x": found}},
        crossref={"crossref_prefixes": {"10.18653"}},
    )
    verify_references([ref(doi="10.18653/v1/x")], srcs)
    assert srcs[2].prefix_calls == []


def test_id_error_charged_only_to_refs_of_that_id_type() -> None:
    # arXiv fails on the batch that holds another ref's arXiv ID; the DOI-only
    # ref is not affected and its DOI verdict still stands.
    srcs = fakes(
        arxiv={"id_error": SourceError("bad_response", "bad feed")},
        crossref={"crossref_prefixes": {"10.18653"}},
    )
    fabricated = ref(FABRICATED, key="fake", doi="10.18653/v1/2099.fake-1")
    preprint = ref(key="pre", arxiv_id="1706.03762")
    fake_result, pre_result = verify_references([fabricated, preprint], srcs).results
    assert fake_result.status is RefStatus.NOT_FOUND
    assert fake_result.source_errors == {}
    assert diff(fake_result, "doi").note == "does not exist"
    assert not any(q.source == "arxiv" and q.kind == "id" for q in fake_result.sent)
    assert pre_result.source_errors == {"arxiv": "bad_response: bad feed"}
    assert diff(pre_result, "arxiv_id").status is DiffStatus.unchecked


def test_id_record_accepted_by_authors_year_matches_its_id() -> None:
    # S2 is down; the cited arXiv ID resolves to the preprint under an older
    # title (L5) and DBLP finds the published version by title.
    preprint = rec(
        "arxiv",
        "Attention Mechanisms Suffice for Sequence Transduction",
        venue="arXiv",
        arxiv_id="1706.03762",
        identifier="1706.03762",
    )
    published = rec("dblp")
    srcs = fakes(
        s2={"error": DOWN},
        dblp={"by_title_map": {TITLE: [published]}},
        arxiv={"ids": {"arxiv:1706.03762": preprint}},
    )
    (result,) = verify_references([ref(arxiv_id="1706.03762")], srcs).results
    assert result.status in {RefStatus.MATCH, RefStatus.PARTIAL_MINOR}
    assert result.versions == [published, preprint]
    assert diff(result, "arxiv_id").status is DiffStatus.match
    assert diff(result, "title").status is DiffStatus.match


def test_unrelated_id_record_not_a_version() -> None:
    # The DOI resolves to the cited work; the arXiv ID to an unrelated one that
    # is accepted only because an ID resolved to it. It must not become a
    # version or a match.
    right = rec("semantic_scholar", doi="10.5555/aiayn", identifier="s2-right")
    unrelated = rec(
        "arxiv",
        "Graph Convolutional Networks for Molecules",
        authors=["Jane Doe"],
        year=2010,
        venue="arXiv",
        arxiv_id="1001.00001",
        identifier="1001.00001",
    )
    srcs = fakes(
        s2={"ids": {"doi:10.5555/aiayn": right}},
        arxiv={"ids": {"arxiv:1001.00001": unrelated}},
    )
    cited = ref(doi="10.5555/aiayn", arxiv_id="1001.00001")
    (result,) = verify_references([cited], srcs).results
    assert result.versions == [right]
    arxiv_id = diff(result, "arxiv_id")
    assert arxiv_id.status is DiffStatus.major
    assert arxiv_id.note == (
        "resolves to a different work: 'Graph Convolutional Networks for Molecules'"
    )
    assert diff(result, "doi").status is DiffStatus.match
    assert result.status is RefStatus.PARTIAL_MAJOR


def test_circuit_breaker_stops_calling_a_down_source() -> None:
    titles = [f"{TITLE} part {i}" for i in range(5)]
    srcs = fakes(s2={"error": DOWN})
    results = verify_references([ref(t, key=t) for t in titles], srcs).results
    assert srcs[0].title_calls == [(titles[0], None)]
    assert srcs[0].requests == 1
    assert all(
        r.source_errors.get("semantic_scholar") == "network: down" for r in results
    )
    assert all(r.status is RefStatus.UNVERIFIABLE for r in results)
    assert "semantic_scholar" in results[0].sources_queried
    assert all("semantic_scholar" not in r.sources_queried for r in results[1:])
    assert all(q.source != "semantic_scholar" for r in results[1:] for q in r.sent)
    # The other sources keep answering every reference.
    assert len(srcs[1].title_calls) == 5


def test_circuit_breaker_trips_in_the_id_phase() -> None:
    srcs = fakes(s2={"error": SourceError("timeout", "slow")})
    verify_references([ref(doi="10.5555/a"), ref(key="b")], srcs)
    assert len(srcs[0].id_calls) == 1
    assert srcs[0].title_calls == []


def test_http_error_does_not_trip_the_breaker() -> None:
    titles = [f"{TITLE} part {i}" for i in range(5)]
    srcs = fakes(s2={"error": SourceError("http", "HTTP 400")})
    results = verify_references([ref(t, key=t) for t in titles], srcs).results
    assert len(srcs[0].title_calls) == 5
    assert all(
        r.source_errors.get("semantic_scholar") == "http: HTTP 400" for r in results
    )
    assert all("semantic_scholar" in r.sources_queried for r in results)


def test_doi_not_missing_when_another_source_resolves_it() -> None:
    # Crossref does not know a DataCite DOI; Semantic Scholar resolves it.
    found = rec("semantic_scholar", doi="10.48550/x")
    srcs = fakes(s2={"ids": {"doi:10.48550/x": found}})
    (result,) = verify_references([ref(doi="10.48550/x")], srcs).results
    assert result.status is RefStatus.MATCH
    assert diff(result, "doi").status is DiffStatus.match
    assert srcs[0].title_calls == []
    assert srcs[1].title_calls == []
    assert result.sources_queried == ["semantic_scholar", "crossref"]


def test_doi_unknown_not_missing_when_a_source_fails() -> None:
    srcs = fakes(
        s2={"error": DOWN},
        dblp={"by_title_map": {TITLE: [rec("dblp")]}},
    )
    (result,) = verify_references([ref(doi="10.9999/missing")], srcs).results
    assert diff(result, "doi").status is DiffStatus.unchecked
    assert result.status is RefStatus.MATCH
    assert result.source_errors == {"semantic_scholar": "network: down"}


def test_versions_arxiv_and_acl_year_minor() -> None:
    acl = rec(
        "semantic_scholar",
        venue="Proceedings of the 58th Annual Meeting of the Association for"
        " Computational Linguistics",
        year=2020,
        arxiv_id="1910.00001",
        identifier="s2-acl",
    )
    preprint = rec(
        "arxiv",
        venue="arXiv",
        year=2019,
        arxiv_id="1910.00001",
        identifier="1910.00001",
    )
    journal_ref = rec(
        "arxiv",
        venue="ACL 2020",
        year=2020,
        arxiv_id="1910.00001",
        identifier="1910.00001#journal_ref",
    )
    srcs = fakes(
        s2={"ids": {"arxiv:1910.00001": acl}},
        arxiv={"ids": {"arxiv:1910.00001": preprint}},
    )
    cited = ref(venue="ACL", year=2019, arxiv_id="1910.00001")
    (result,) = verify_references([cited], srcs).results
    assert result.versions == [acl, preprint]
    assert diff(result, "year").status is DiffStatus.minor
    assert diff(result, "venue").status is DiffStatus.match
    assert diff(result, "arxiv_id").status is DiffStatus.match
    assert result.status is RefStatus.PARTIAL_MINOR
    assert all(not s.title_calls for s in srcs)

    # A journal_ref record groups with its main arXiv record by the shared ID.
    srcs = fakes(arxiv={"by_title_map": {TITLE: [preprint, journal_ref]}})
    (result,) = verify_references([ref(venue="ACL", year=2019)], srcs).results
    assert result.versions == [preprint, journal_ref]


def test_fallback_only_when_primary_fails_to_accept() -> None:
    other = "Neural Machine Translation by Jointly Learning to Align and Translate"
    late = rec("crossref", other, authors=["Dzmitry Bahdanau"], year=2015)
    srcs = fakes(
        s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}},
        crossref={"by_title_map": {other: [late]}},
    )
    refs = [
        ref(),
        ref(other, key="b", authors=["Dzmitry Bahdanau"], year=2015, venue=""),
    ]
    outcome = verify_references(refs, srcs)
    assert [r.status for r in outcome.results] == [RefStatus.MATCH, RefStatus.MATCH]
    assert outcome.results[1].versions == [late]
    assert srcs[2].title_calls == [(other, None)]
    assert srcs[3].title_calls == [(other, None)]
    assert outcome.results[0].sources_queried == ["semantic_scholar", "dblp"]

    srcs = fakes(s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}})
    verify_references([ref()], srcs)
    assert srcs[2].title_calls == [] and srcs[3].title_calls == []
    assert srcs[2].requests == 0 and srcs[3].requests == 0


def test_title_search_retries_with_acronym_hyphen() -> None:
    cited = "A survey on LLMbased conversational user simulation"
    hyphenated = "A survey on LLM-based conversational user simulation"
    found = rec("arxiv", "A Survey on LLM-based Conversational User Simulation", year=2026)
    srcs = fakes(arxiv={"by_title_map": {hyphenated: [found]}})
    outcome = verify_references([ref(cited, year=2026, venue="")], srcs)
    assert outcome.results[0].status is RefStatus.MATCH
    assert outcome.results[0].versions == [found]
    assert srcs[3].title_calls == [(cited, None), (hyphenated, None)]
    assert srcs[0].title_calls == [(cited, None), (hyphenated, None)]


def test_title_search_retries_with_dropped_line_break_hyphen() -> None:
    cited = "Text embeddings by weaklysupervised contrastive pre-training"
    hyphenated = "Text embeddings by weakly-supervised contrastive pre-training"
    found = rec(
        "semantic_scholar",
        "Text Embeddings by Weakly-Supervised Contrastive Pre-training",
        year=2022,
    )
    srcs = fakes(s2={"by_title_map": {hyphenated: [found]}})
    cited_ref = ref(cited, year=2022, venue="").model_copy(update={"title_hyphenated": hyphenated})
    outcome = verify_references([cited_ref], srcs)
    assert outcome.results[0].versions == [found]
    assert outcome.results[0].title_level is not None
    assert srcs[0].title_calls == [(cited, None), (hyphenated, None)]


def test_arxiv_title_fallback_sends_one_batched_request() -> None:
    import httpx

    from arrcheck.refs.sources.arxiv import ArxivSource

    feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
        "<opensearch:totalResults>1</opensearch:totalResults>"
        "<entry><id>http://arxiv.org/abs/1706.03762v7</id>"
        "<published>2017-06-12T00:00:00Z</published><title>Attention Is All You Need</title>"
        "<author><name>Ashish Vaswani</name></author><author><name>Noam Shazeer</name></author>"
        "</entry></feed>"
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=feed)

    arxiv = ArxivSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    s2, dblp, crossref, _ = fakes()
    refs = [ref(), ref("Graph neural networks for parsing", key="b", year=2017, venue="")]
    results = verify_references(refs, [s2, dblp, crossref, arxiv]).results
    title_searches = [r for r in seen if 'ti:"' in r.url.params.get("search_query", "")]
    assert len(title_searches) == 1 and " OR " in title_searches[0].url.params["search_query"]
    # Found and accepted from the batch (the arXiv venue differs from "NeurIPS").
    assert results[0].versions[0].arxiv_id == "1706.03762"
    assert diff(results[0], "title").status is DiffStatus.match
    # Each reference lists only its own title among the queries sent to arXiv.
    sent = [q.query for q in results[1].sent if q.source == "arxiv" and q.kind == "title"]
    assert sent == ["Graph neural networks for parsing"]
    assert results[1].status is RefStatus.NOT_FOUND


def test_title_search_retries_with_closed_version_number() -> None:
    cited = "Qwen2. 5-vl technical report"
    closed = "Qwen2.5-vl technical report"
    found = rec("arxiv", "Qwen2.5-VL Technical Report", year=2025)
    srcs = fakes(arxiv={"by_title_map": {closed: [found]}})
    outcome = verify_references([ref(cited, year=2025, venue="")], srcs)
    assert outcome.results[0].versions == [found]
    assert srcs[3].title_calls == [(cited, None), (closed, None)]


def test_no_hyphen_retry_without_acronym_run_or_after_a_hit() -> None:
    srcs = fakes()
    verify_references([ref("Neural machine translation", venue="")], srcs)
    assert srcs[0].title_calls == [("Neural machine translation", None)]

    cited = "A survey on LLMbased simulation"
    srcs = fakes(s2={"by_title_map": {cited: [rec("semantic_scholar", cited)]}})
    verify_references([ref(cited, venue="")], srcs)
    assert srcs[0].title_calls == [(cited, None)]


def test_dblp_surname_requery_only_when_ambiguous() -> None:
    mine = rec("dblp", identifier="dblp-1")
    namesake = rec("dblp", authors=["Somebody Else"], year=2021, identifier="dblp-2")
    srcs = fakes(
        dblp={
            "by_title_map": {
                TITLE: [namesake, mine],
                (TITLE, "vaswani"): [mine],
            }
        }
    )
    (result,) = verify_references([ref()], srcs).results
    assert srcs[1].title_calls == [(TITLE, None), (TITLE, "vaswani")]
    assert result.versions == [mine]
    assert result.status is RefStatus.MATCH
    assert (
        SentQuery(source="dblp", kind="title+surname", query=f"{TITLE} vaswani")
        in result.sent
    )

    # Two records of the same work (shared DOI): no re-query.
    twin = rec("dblp", identifier="dblp-3", doi="10.5555/aiayn")
    twin2 = rec("dblp", identifier="dblp-4", doi="10.5555/aiayn", venue="CoRR")
    srcs = fakes(dblp={"by_title_map": {TITLE: [twin, twin2]}})
    verify_references([ref()], srcs)
    assert srcs[1].title_calls == [(TITLE, None)]

    # A single candidate: no re-query.
    srcs = fakes(dblp={"by_title_map": {TITLE: [mine]}})
    verify_references([ref()], srcs)
    assert srcs[1].title_calls == [(TITLE, None)]


def test_pairing_not_cited_no_lookup() -> None:
    bib = [
        ref(f"Study {i} of neural dependency parsing", key=f"b{i}") for i in range(300)
    ]
    pdf = [
        ref(
            "",
            key=f"pdf:{n}",
            origin="pdf",
            raw=f"A. Author. 2020. Study {i} of neural de- pendency parsing. In ACL.",
            location=RefLocation(page=9, bbox=(72.0, 100.0 + n, 300.0, 120.0 + n)),
        )
        for n, i in enumerate((7, 123), start=1)
    ]
    to_verify, not_cited = pair_bib_with_pdf(bib, pdf)
    assert [r.key for r in to_verify] == ["b7", "b123"]
    assert len(not_cited) == 298
    assert "b7" not in {r.key for r in not_cited}

    titles = [r.title for r in to_verify]
    srcs = fakes(s2={"by_title_map": {t: [rec("semantic_scholar", t)] for t in titles}})
    outcome = verify_references(to_verify, srcs)
    assert srcs[0].title_calls == [(t, None) for t in titles]
    assert srcs[1].title_calls == [(t, None) for t in titles]
    assert outcome.requests == 4


def test_pairing_takes_pdf_location() -> None:
    loc = RefLocation(page=11, bbox=(70.0, 200.0, 290.0, 230.0))
    bib = [
        ref(key="vaswani2017"),
        ref("BERT Rediscovered", key="short"),
        ref("Deep Learning", key="short_not_cited"),
        ref("", key="untitled"),
    ]
    pdf = [
        ref(
            "Attention is all you need",
            key="pdf:1",
            origin="pdf",
            raw="Ashish Vaswani et al. 2017. Attention is all you need. In NeurIPS.",
            location=loc,
        ),
        ref(
            "BERT Rediscovered",
            key="pdf:2",
            origin="pdf",
            raw="I. Tenney. 2019. BERT Rediscovered. In ACL.",
        ),
        ref(
            "Deep Learning for Natural Language Processing",
            key="pdf:3",
            origin="pdf",
            raw="X. Y. 2018. Deep Learning for Natural Language Processing. Book.",
        ),
    ]
    to_verify, not_cited = pair_bib_with_pdf(bib, pdf)
    assert [r.key for r in to_verify] == ["vaswani2017", "short", "pdf:3"]
    assert to_verify[0].location == loc
    assert to_verify[0].origin == "bib"
    assert to_verify[0].venue == "NeurIPS"
    assert to_verify[0].pdf_raw == pdf[0].raw
    assert to_verify[2] == pdf[2]
    # An untitled bib entry cannot be paired, so it is never looked up.
    assert [r.key for r in not_cited] == ["short_not_cited", "untitled"]


def test_paired_bib_web_reference_is_judged_by_its_pdf_text() -> None:
    title = "Qwen3 technical report and model weights"
    url = "https://qwenlm.github.io/blog/qwen3"
    bib = [ref(title, key="qwen3", authors=["Qwen Team"], year=2025, venue="")]
    pdf = [ref(title, key="pdf:1", origin="pdf", raw=f"Qwen Team. 2025. {title}. {url}.")]
    to_verify, _ = pair_bib_with_pdf(bib, pdf)
    links = FakeLinks({url: LinkCheck("mentions_title")})
    (result,) = verify_references(to_verify, fakes(), links=links).results
    assert result.ref.origin == "bib"
    assert result.status is RefStatus.NOT_A_PAPER
    assert result.note == f"not a paper: the entry links to {url}; the page mentions the title"


def test_pairing_without_pdf_entries_looks_nothing_up() -> None:
    bib = [ref(key="a"), ref("Deep Learning", key="b")]
    assert pair_bib_with_pdf(bib, []) == ([], bib)


def test_log_line_before_requests() -> None:
    srcs = fakes(s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}})
    seen: list[tuple[str, int]] = []

    def log(message: str) -> None:
        seen.append((message, sum(s.requests for s in srcs)))

    refs = [ref(key="a", doi="10.5555/x"), ref(key="b"), ref("", key="c")]
    verify_references(refs, srcs, log=log)
    assert seen == [
        (
            "Checking 2 references: 1 by DOI/arXiv ID, 1 by title (Semantic Scholar,"
            " DBLP; Crossref and arXiv as fallback).",
            0,
        )
    ]


def test_rate_limited_trips_the_breaker() -> None:
    titles = [f"{TITLE} part {i}" for i in range(5)]
    srcs = fakes(dblp={"error": SourceError("rate_limited", "HTTP 202 challenge")})
    verify_references([ref(t, key=t) for t in titles], srcs)
    assert len(srcs[1].title_calls) == 1


def test_pdf_and_1_others_is_truncation_not_a_count() -> None:
    from arrcheck.refs.pdf_refs import _fields

    gemini = "Gemini: a family of highly capable multimodal models"
    raw = (
        "Gemini Team, Rohan Anil, Sebastian Borgeaud, Katie Millican, and 1 others. "
        f"2023. {gemini}. arXiv preprint arXiv:2312.11805."
    )
    fields = _fields(raw)
    cited = CitedRef(key="pdf:1", origin="pdf", raw=raw, **fields)  # type: ignore[arg-type]
    cited_authors = ["Gemini Team", "Rohan Anil", "Sebastian Borgeaud", "Katie Millican"]
    found = rec(
        "semantic_scholar",
        gemini,
        authors=cited_authors + [f"Extra Author{i}" for i in range(5)],
        year=2023,
        venue="arXiv.org",
    )
    srcs = fakes(s2={"by_title_map": {gemini: [found]}})
    (result,) = verify_references([cited], srcs).results
    authors = diff(result, "authors")
    assert authors.status is DiffStatus.minor
    assert [i.kind for i in authors.items] == [DiffKind.truncated]


def test_reprint_year_minor_when_title_and_authors_match() -> None:
    srcs = fakes(s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}})
    (result,) = verify_references([ref(year=2021)], srcs).results
    assert diff(result, "year").status is DiffStatus.minor
    assert result.status is RefStatus.PARTIAL_MINOR


def test_year_far_off_major_when_authors_differ() -> None:
    srcs = fakes(s2={"by_title_map": {TITLE: [rec("semantic_scholar")]}})
    cited = ref(year=2021, authors=["Ashish Vaswany", "Noam Shazeer"])
    (result,) = verify_references([cited], srcs).results
    assert diff(result, "year").status is DiffStatus.major


BLOCKED = SourceError("blocked", "dblp.org: HTTP 202 bot-check page")


def test_not_found_when_only_dblp_fails() -> None:
    # DBLP is optional: Semantic Scholar, Crossref and arXiv answered with no match.
    srcs = fakes(dblp={"error": BLOCKED})
    (result,) = verify_references([ref()], srcs).results
    assert result.status is RefStatus.NOT_FOUND
    assert result.source_errors == {"dblp": "blocked: dblp.org: HTTP 202 bot-check page"}


def test_unverifiable_when_a_fallback_source_fails_besides_dblp() -> None:
    srcs = fakes(dblp={"error": BLOCKED}, arxiv={"error": DOWN})
    (result,) = verify_references([ref()], srcs).results
    assert result.status is RefStatus.UNVERIFIABLE
    assert set(result.source_errors) == {"dblp", "arxiv"}


def test_unverifiable_when_only_dblp_was_asked() -> None:
    srcs = [FakeSource("dblp", error=BLOCKED)]
    (result,) = verify_references([ref()], srcs).results
    assert result.status is RefStatus.UNVERIFIABLE


def test_blocked_trips_the_breaker() -> None:
    titles = [f"{TITLE} part {i}" for i in range(5)]
    srcs = fakes(dblp={"error": BLOCKED})
    results = verify_references([ref(t, key=t) for t in titles], srcs).results
    assert len(srcs[1].title_calls) == 1
    assert all(r.status is RefStatus.NOT_FOUND for r in results)


def test_tripped_source_still_answers_from_its_cache(tmp_path) -> None:
    from pathlib import Path

    import httpx

    from arrcheck.refs.cache import ResponseCache
    from arrcheck.refs.sources.dblp import DblpSource

    body = (Path(__file__).parent / "fixtures" / "dblp_single.json").read_text("utf-8")
    seen: list[httpx.Request] = []

    def dblp(status: int) -> DblpSource:
        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(status, text=body)

        return DblpSource(
            cache=ResponseCache(tmp_path),
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep=lambda s: None,
        )

    dblp(200).by_title(TITLE)  # an earlier run cached this answer
    seen.clear()
    s2, _, crossref, arxiv = fakes()
    other = "Neural Machine Translation by Jointly Learning to Align and Translate"
    # Cited as the cached record lists the authors: no DBLP name-forms query.
    refs = [ref(other, key="a"), ref(key="b", authors=["Ashish Vaswani"])]
    down, cached = verify_references(refs, [s2, dblp(429), crossref, arxiv]).results
    assert len(seen) == 4  # the first lookup and its 3 retries, then nothing
    assert down.source_errors["dblp"].startswith("rate_limited")
    assert "dblp" not in cached.source_errors
    assert [v.source for v in cached.versions] == ["dblp"]


def _pdf_entry(n: int, title: str, raw_title: str = "") -> CitedRef:
    return ref(
        title,
        key=f"pdf:{n}",
        origin="pdf",
        raw=f"A. Author. 2020. {raw_title or title}. In ACL.",
        location=RefLocation(page=9, bbox=(72.0, 100.0 * n, 300.0, 100.0 * n + 20)),
    )


PREFIX_BIB = [
    ref("Learning to Rank", key="short"),
    ref("Learning to Rank Documents", key="long"),
]


def test_pairing_prefers_exact_title() -> None:
    pdf = [
        _pdf_entry(1, "Learning to Rank Documents"),
        _pdf_entry(2, "Learning to Rank"),
    ]
    to_verify, not_cited = pair_bib_with_pdf(PREFIX_BIB, pdf)
    assert not_cited == []
    assert [(r.key, r.location) for r in to_verify] == [
        ("short", pdf[1].location),
        ("long", pdf[0].location),
    ]


def test_pairing_longest_title_first_without_parsed_pdf_titles() -> None:
    pdf = [
        _pdf_entry(1, "", "Learning to Rank Documents"),
        _pdf_entry(2, "", "Learning to Rank"),
    ]
    to_verify, not_cited = pair_bib_with_pdf(PREFIX_BIB, pdf)
    assert not_cited == []
    assert [(r.key, r.location) for r in to_verify] == [
        ("short", pdf[1].location),
        ("long", pdf[0].location),
    ]


def test_same_title_prefers_record_with_cited_authors_and_year() -> None:
    # Two different papers share the title; the DBLP one is the cited one.
    other = rec("semantic_scholar", authors=["John Doe"], year=2005)
    mine = rec("dblp")
    srcs = fakes(
        s2={"by_title_map": {TITLE: [other]}}, dblp={"by_title_map": {TITLE: [mine]}}
    )
    (result,) = verify_references([ref()], srcs).results
    assert result.versions == [mine]
    assert result.status is RefStatus.MATCH


def test_cached_answers_count_as_queried_but_not_as_sent() -> None:
    cached = {"cached": True}
    srcs = fakes(s2=cached, dblp=cached, crossref=cached, arxiv=cached)
    found = rec("semantic_scholar", "BERT")
    srcs[0].by_title_map["BERT"] = [found]
    outcome = verify_references([ref(), ref("BERT", key="bert", doi="10.5555/b")], srcs)
    missing, match = outcome.results
    assert missing.status is RefStatus.NOT_FOUND
    assert missing.sources_queried == ["semantic_scholar", "dblp", "crossref", "arxiv"]
    assert match.status is RefStatus.MATCH
    assert match.sources_queried == ["semantic_scholar", "crossref", "dblp"]
    assert [r.sent for r in outcome.results] == [[], []]
    assert outcome.sent == []
    assert outcome.requests == 0


YING_CITED = ["Zhitao Ying", "Jure Leskovec"]
YING_RECORD = ["R. Ying", "Jure Leskovec"]
YING_FORMS = [["Rex Ying", "Zhitao Ying"], ["Jure Leskovec"]]


def test_dblp_name_forms_resolve_a_cited_author_not_in_record() -> None:
    found = rec("semantic_scholar", authors=YING_RECORD)
    srcs = fakes(
        s2={"by_title_map": {TITLE: [found]}},
        dblp={"name_forms_map": {TITLE: YING_FORMS}},
    )
    (result,) = verify_references([ref(authors=YING_CITED)], srcs).results
    assert srcs[1].forms_calls == [TITLE]
    assert diff(result, "authors").status is DiffStatus.match
    assert result.status is RefStatus.MATCH
    assert SentQuery(source="dblp", kind="title", query=TITLE) in result.sent


def test_dblp_name_forms_query_sends_the_dblp_record_title_once() -> None:
    s2 = rec("semantic_scholar", authors=YING_RECORD)
    dblp = rec("dblp", TITLE.lower(), authors=YING_RECORD)
    srcs = fakes(
        s2={"by_title_map": {TITLE: [s2]}},
        dblp={"by_title_map": {TITLE: [dblp]}, "name_forms_map": {}},
    )
    verify_references([ref(authors=YING_CITED)], srcs)
    assert srcs[1].forms_calls == [TITLE.lower()]


def test_other_person_with_the_surname_stays_flagged() -> None:
    found = rec("semantic_scholar", authors=YING_RECORD)
    srcs = fakes(
        s2={"by_title_map": {TITLE: [found]}},
        dblp={"name_forms_map": {TITLE: YING_FORMS}},
    )
    cited = ref(authors=["Jane Ying", "Jure Leskovec"])
    (result,) = verify_references([cited], srcs).results
    assert srcs[1].forms_calls == [TITLE]
    assert result.status is RefStatus.PARTIAL_MAJOR


def test_no_dblp_name_forms_query_when_cited_authors_are_in_record() -> None:
    # Only a record author is missing from the citation: nothing to resolve.
    found = rec("semantic_scholar", authors=[*AUTHORS, "Ed Chi"])
    srcs = fakes(
        s2={"by_title_map": {TITLE: [found]}},
        dblp={"name_forms_map": {TITLE: []}},
    )
    verify_references([ref()], srcs)
    assert srcs[1].forms_calls == []


def test_failed_dblp_name_forms_query_keeps_the_difference() -> None:
    found = rec("semantic_scholar", authors=YING_RECORD)
    srcs = fakes(
        s2={"by_title_map": {TITLE: [found]}},
        dblp={"name_forms_map": {TITLE: YING_FORMS}, "forms_error": DOWN},
    )
    (result,) = verify_references([ref(authors=YING_CITED)], srcs).results
    assert srcs[1].forms_calls == [TITLE]
    assert result.status is RefStatus.PARTIAL_MAJOR
    assert DiffKind.not_in_record in [i.kind for i in diff(result, "authors").items]
    assert result.source_errors == {"dblp": "network: down"}


class _BlockedSearch(FakeSource):
    """DBLP whose search serves a bot check while its SPARQL endpoint answers."""

    def by_title(self, title: str, surname: str | None = None) -> list[SourceRecord]:
        super().by_title(title, surname)
        raise SourceError("blocked", "bot check")


def test_blocked_dblp_search_does_not_stop_the_name_forms_query() -> None:
    found = rec("semantic_scholar", authors=YING_RECORD)
    s2, _, crossref, arxiv = fakes(s2={"by_title_map": {TITLE: [found]}})
    dblp = _BlockedSearch("dblp", name_forms_map={TITLE: YING_FORMS})
    srcs = (s2, dblp, crossref, arxiv)
    (result,) = verify_references([ref(authors=YING_CITED)], srcs).results
    assert dblp.forms_calls == [TITLE]
    assert result.status is RefStatus.MATCH
    assert result.source_errors == {"dblp": "blocked: bot check"}


def test_failed_dblp_name_forms_query_is_not_repeated_for_later_refs() -> None:
    bert = rec("semantic_scholar", "BERT", authors=YING_RECORD)
    srcs = fakes(
        s2={"by_title_map": {TITLE: [rec("semantic_scholar", authors=YING_RECORD)]}},
        dblp={"name_forms_map": {}, "forms_error": DOWN},
    )
    srcs[0].by_title_map["BERT"] = [bert]
    refs = [ref(authors=YING_CITED), ref("BERT", key="bert", authors=YING_CITED)]
    verify_references(refs, srcs)
    assert srcs[1].forms_calls == [TITLE]
