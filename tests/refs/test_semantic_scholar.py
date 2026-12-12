"""Tests for the Semantic Scholar source."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from arrcheck.refs.sources.semantic_scholar import SemanticScholarSource

FIX = Path(__file__).parent / "fixtures"


def make(handler, api_key: str | None = None):
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    src = SemanticScholarSource(
        cache=None,
        api_key=api_key,
        client=httpx.Client(transport=httpx.MockTransport(wrapped)),
        sleep=lambda s: None,
    )
    return src, seen


def batch_fixture(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=(FIX / "s2_batch.json").read_text("utf-8"))


def test_s2_batch_maps_fields() -> None:
    src, seen = make(batch_fixture)
    out = src.by_ids(["10.5555/3295222.3295349"], ["9999.99999"])
    rec = out["doi:10.5555/3295222.3295349"]
    assert rec is not None
    assert rec.source == "semantic_scholar"
    assert rec.identifier == "204e3073870fae3d05bcbc2f6a8e263d9b72e776"
    assert rec.title == "Attention is All you Need"
    assert rec.authors == ["Ashish Vaswani", "Noam M. Shazeer"]
    assert rec.year == 2017
    assert rec.venue == "Neural Information Processing Systems"
    assert rec.doi == "10.5555/3295222.3295349"
    assert rec.arxiv_id == "1706.03762"
    req = seen[0]
    assert req.method == "POST"
    assert str(req.url).startswith("https://api.semanticscholar.org/graph/v1/paper/batch")
    assert req.url.params["fields"] == (
        "title,authors,year,venue,publicationVenue,externalIds,journal,url"
    )
    assert json.loads(req.content) == {
        "ids": ["DOI:10.5555/3295222.3295349", "ARXIV:9999.99999"]
    }
    assert [(q.kind, q.query) for q in src.sent] == [
        ("id", "DOI:10.5555/3295222.3295349"),
        ("id", "ARXIV:9999.99999"),
    ]


def test_s2_batch_null_is_none() -> None:
    src, _ = make(batch_fixture)
    out = src.by_ids(["10.5555/3295222.3295349"], ["9999.99999"])
    assert out["arxiv:9999.99999"] is None
    assert set(out) == {"doi:10.5555/3295222.3295349", "arxiv:9999.99999"}


def test_s2_batch_chunks_500() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[None] * len(json.loads(request.content)["ids"]))

    src, seen = make(handler)
    out = src.by_ids([f"10.1/{i}" for i in range(501)], [])
    assert len(seen) == 2
    assert [len(json.loads(r.content)["ids"]) for r in seen] == [500, 1]
    assert len(out) == 501 and all(v is None for v in out.values())


def test_s2_api_key_header(monkeypatch) -> None:
    monkeypatch.delenv("S2_API_KEY", raising=False)
    src, seen = make(batch_fixture, api_key="secret")
    src.by_ids(["10.1/a"], ["1706.03762"])
    assert seen[0].headers["x-api-key"] == "secret"
    assert all("secret" not in q.query for q in src.sent)
    src2, seen2 = make(batch_fixture, api_key=None)
    src2.by_ids(["10.1/a"], ["1706.03762"])
    assert "x-api-key" not in seen2[0].headers


def test_s2_match_404_empty() -> None:
    src, _ = make(lambda r: httpx.Response(404, json={"error": "Title match not found"}))
    assert src.by_title("Nonexistent paper") == []


def test_s2_sent_has_no_surname() -> None:
    src, seen = make(
        lambda r: httpx.Response(200, text=(FIX / "s2_match.json").read_text("utf-8"))
    )
    recs = src.by_title("BERT: Pre-training", "Devlin")
    assert seen[0].url.params["query"] == "BERT: Pre-training"
    assert "Devlin" not in str(seen[0].url)
    assert [(q.kind, q.query) for q in src.sent] == [("title", "BERT: Pre-training")]
    assert len(recs) == 1
    assert recs[0].venue == "Proceedings of NAACL"
    assert recs[0].doi == "" and recs[0].arxiv_id == ""


def test_s2_empty_title_no_request() -> None:
    src, seen = make(batch_fixture)
    assert src.by_title("") == []
    assert seen == []


def test_s2_arxiv_doi_dropped() -> None:
    paper = {"paperId": "p", "title": "T", "externalIds": {"DOI": "10.48550/arXiv.1706.03762"}}
    src, _ = make(lambda r: httpx.Response(200, json=[paper]))
    rec = src.by_ids(["10.48550/arxiv.1706.03762"], [])["doi:10.48550/arxiv.1706.03762"]
    assert rec is not None and rec.doi == ""


def test_s2_api_key_from_env(monkeypatch) -> None:
    monkeypatch.setenv("S2_API_KEY", "envkey")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=[None])

    src = SemanticScholarSource(
        cache=None, client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    src.by_ids(["10.1/a"], [])
    assert seen[0].headers["x-api-key"] == "envkey"


def test_s2_requests_are_spaced_one_second_apart() -> None:
    src, _ = make(lambda r: httpx.Response(404))
    assert src._min_interval_s == 1.0
