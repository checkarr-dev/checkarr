"""Tests for the DBLP source."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from arrcheck.refs.model import SentQuery
from arrcheck.refs.sources.base import SourceError
from arrcheck.refs.sources.dblp import DblpSource

FIX = Path(__file__).parent / "fixtures"


def make(fixture: str):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=(FIX / fixture).read_text("utf-8"))

    src = DblpSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    return src, seen


def test_dblp_single_author_dict() -> None:
    src, seen = make("dblp_single.json")
    [rec] = src.by_title("Attention is all you need")
    assert rec.authors == ["Ashish Vaswani"]
    assert rec.year == 2017
    assert rec.venue == "NIPS"
    assert rec.doi == "10.5555/3295222.3295349"
    assert rec.identifier == "conf/nips/VaswaniSPUJGKP17"
    assert rec.source == "dblp"
    params = seen[0].url.params
    assert str(seen[0].url).startswith("https://dblp.org/search/publ/api")
    assert params["q"] == "Attention is all you need"
    assert params["format"] == "json" and params["h"] == "10"


def test_dblp_author_list_and_disambiguation_kept_raw() -> None:
    src, _ = make("dblp_list.json")
    recs = src.by_title("Some ACL Paper")
    assert recs[0].authors == ["Wei Wang 0001", "Jane Doe"]
    assert recs[0].venue == "ACL (1)"


def test_dblp_trailing_period_stripped() -> None:
    src, _ = make("dblp_list.json")
    recs = src.by_title("x")
    assert [r.title for r in recs] == ["Some ACL Paper", "GPT-4 Technical Report"]


def test_dblp_corr_arxiv_id() -> None:
    src, _ = make("dblp_list.json")
    rec = src.by_title("x")[1]
    assert rec.venue == "CoRR"
    assert rec.arxiv_id == "2303.08774"
    assert rec.doi == ""


def test_dblp_surname_in_query_and_sent_kind() -> None:
    src, seen = make("dblp_single.json")
    src.by_title("Attention is all you need", "Vaswani")
    assert seen[0].url.params["q"] == "Attention is all you need Vaswani"
    [q] = src.sent
    assert q.kind == "title+surname"
    assert q.query == "Attention is all you need Vaswani"


def test_dblp_no_hits() -> None:
    src, _ = make("dblp_empty.json")
    assert src.by_title("nothing") == []
    assert src.by_ids(["10.1/a"], ["2303.08774"]) == {}


def test_dblp_bot_check_page_is_blocked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            202,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><head><title>Making sure you're not a bot!</title></head></html>",
        )

    src = DblpSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    with pytest.raises(SourceError) as info:
        src.by_title("Attention is all you need")
    assert info.value.kind == "blocked"


_BOT_PAGE = "<html><head><title>Making sure you're not a bot!</title></head></html>"
DPR = "dense passage retrieval for opendomain question answering"


def blocked_search():
    """DBLP whose search API serves the bot check while SPARQL answers."""
    seen: list[httpx.Request] = []
    titles = (FIX / "dblp_sparql_titles.json").read_text("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "dblp.org":
            return httpx.Response(202, headers={"content-type": "text/html"}, text=_BOT_PAGE)
        return httpx.Response(200, text=titles, headers={"content-type": SPARQL_JSON})

    src = DblpSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    return src, seen


def test_blocked_search_falls_back_to_sparql_title_match() -> None:
    src, seen = blocked_search()
    first, corr = src.by_title(DPR)
    assert [r.url.host for r in seen] == ["dblp.org", "sparql.dblp.org"]
    query = seen[1].url.params["query"]
    assert 'STRSTARTS(?t0, "Dense")' in query  # capitalised like DBLP titles
    assert '"densepassageretrievalforopendomainquestionanswering"' in query
    assert first.identifier == "conf/emnlp/KarpukhinOMLWEC20"
    assert first.title == "Dense Passage Retrieval for Open-Domain Question Answering"
    assert first.authors == ["Vladimir Karpukhin", "Barlas Oguz", "Sewon Min", "Patrick Lewis 0001"]
    assert (first.year, first.venue, first.doi) == (2020, "EMNLP (1)", "10.18653/v1/2020.emnlp-main.550")
    assert corr.arxiv_id == "2004.04906"

    # Later titles skip the blocked API; a surname filters locally, unsent.
    assert [r.identifier for r in src.by_title(DPR, "oguz")] == [first.identifier, corr.identifier]
    assert src.by_title(DPR, "min") == [first]
    assert [r.url.host for r in seen[2:]] == ["sparql.dblp.org", "sparql.dblp.org"]
    assert src.sent[-1] == SentQuery(source="dblp", kind="title", query=DPR)


def test_sparql_stopped_for_the_run_after_a_refusal(tmp_path: Path) -> None:
    from arrcheck.refs.cache import ResponseCache

    seen: list[httpx.Request] = []
    titles = (FIX / "dblp_sparql_titles.json").read_text("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "dblp.org":
            return httpx.Response(202, headers={"content-type": "text/html"}, text=_BOT_PAGE)
        if "densepassage" in request.url.params["query"]:
            return httpx.Response(200, text=titles, headers={"content-type": SPARQL_JSON})
        return httpx.Response(429, text="slow down")

    src = DblpSource(
        cache=ResponseCache(tmp_path),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    assert len(src.by_title(DPR)) == 2
    with pytest.raises(SourceError) as info:
        src.by_title("Some other title")
    assert info.value.kind == "rate_limited"
    asked = len(seen)

    # The endpoint is not asked again; cached answers still come back.
    assert len(src.by_title(DPR)) == 2
    with pytest.raises(SourceError):
        src.by_title("A third title")
    with pytest.raises(SourceError):
        src.name_forms(GNN)
    assert len(seen) == asked


def test_other_search_errors_do_not_fall_back() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(500, text="oops")

    src = DblpSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    with pytest.raises(SourceError):
        src.by_title(DPR)
    assert {r.url.host for r in seen} == {"dblp.org"}


SPARQL_JSON = "application/sparql-results+json"


def sparql(body: str | None = None, status: int = 200):
    seen: list[httpx.Request] = []
    if body is None:
        body = (FIX / "dblp_sparql_names.json").read_text("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, text=body, headers={"content-type": SPARQL_JSON})

    src = DblpSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    return src, seen


GNN = "GNNExplainer: Generating Explanations for Graph Neural Networks"


def test_name_forms_groups_names_by_creator() -> None:
    src, _ = sparql()
    forms = src.name_forms(GNN)
    assert ["Rex Ying", "Zhitao Ying"] in forms
    assert ["Jure Leskovec"] in forms
    assert len(forms) == 5


def test_name_forms_query_sends_only_the_title() -> None:
    src, seen = sparql()
    src.name_forms(GNN)
    [request] = seen
    assert str(request.url).startswith("https://sparql.dblp.org/sparql")
    assert set(request.url.params) == {"query", "format"}
    query = request.url.params["query"]
    # Prefix filter on the first word (fast), then the folded title.
    assert 'STRSTARTS(?t, "GNNExplainer")' in query
    assert '"gnnexplainergeneratingexplanationsforgraphneuralnetworks"' in query
    assert src.sent == [SentQuery(source="dblp", kind="title", query=GNN)]


def test_name_forms_escapes_a_leading_quote() -> None:
    src, seen = sparql()
    src.name_forms('"Why Should I Trust You?": Explaining Predictions')
    assert 'STRSTARTS(?t, "\\"Why")' in seen[0].url.params["query"]


def test_name_forms_without_ascii_letters_sends_nothing() -> None:
    src, seen = sparql()
    assert src.name_forms("表示学习") == []
    assert src.name_forms("") == []
    assert seen == []


def test_name_forms_bad_body_raises() -> None:
    src, _ = sparql('{"head": {}}')
    with pytest.raises(SourceError) as info:
        src.name_forms(GNN)
    assert info.value.kind == "bad_response"


def test_name_forms_invalid_query_raises() -> None:
    src, _ = sparql('{"exception": "Invalid SPARQL query"}', status=400)
    with pytest.raises(SourceError) as info:
        src.name_forms(GNN)
    assert info.value.kind == "http"


EMPTY_SPARQL = '{"head": {"vars": []}, "results": {"bindings": []}}'


@pytest.mark.parametrize(
    ("title", "prefixes"),
    [
        # Lower-case names DBLP keeps as written: capitalised first, then as cited.
        ("node2vec: Scalable Feature Learning for Networks", ["Node2vec", "node2vec"]),
        ("wav2vec 2.0: A Framework for Self-Supervised Learning", ["Wav2vec", "wav2vec"]),
        # No colon after the first word in the citation, one in DBLP's title.
        ("BERT Pre-training of Deep Bidirectional Transformers", ["BERT"]),
    ],
)
def test_sparql_title_prefix_is_the_first_word_in_both_cases(title: str, prefixes: list[str]) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "dblp.org":
            return httpx.Response(202, headers={"content-type": "text/html"}, text=_BOT_PAGE)
        return httpx.Response(200, text=EMPTY_SPARQL, headers={"content-type": SPARQL_JSON})

    src = DblpSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    assert src.by_title(title) == []
    queries = [r.url.params["query"] for r in seen if r.url.host == "sparql.dblp.org"]
    assert [q.split('STRSTARTS(?t0, "')[1].split('"')[0] for q in queries] == prefixes


def test_name_forms_tries_the_capitalised_first_word() -> None:
    names = (FIX / "dblp_sparql_names.json").read_text("utf-8")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = names if 'STRSTARTS(?t, "Gnnexplainer")' in request.url.params["query"] else EMPTY_SPARQL
        return httpx.Response(200, text=body, headers={"content-type": SPARQL_JSON})

    src = DblpSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    assert len(src.name_forms("gnnexplainer: generating explanations for graph neural networks")) == 5
    assert len(seen) == 2
