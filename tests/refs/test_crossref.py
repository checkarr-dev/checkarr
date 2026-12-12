"""Tests for the Crossref source."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from arrcheck.refs.sources.crossref import CrossrefSource

FIX = Path(__file__).parent / "fixtures"


def make(handler, mailto: str | None = None):
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    src = CrossrefSource(
        cache=None,
        mailto=mailto,
        client=httpx.Client(transport=httpx.MockTransport(wrapped)),
        sleep=lambda s: None,
    )
    return src, seen


def fixture(name: str):
    return lambda r: httpx.Response(200, text=(FIX / name).read_text("utf-8"))


def test_crossref_work_maps_fields() -> None:
    src, seen = make(fixture("crossref_work.json"))
    out = src.by_ids(["10.18653/v1/n19-1423"], ["1706.03762"])
    assert set(out) == {"doi:10.18653/v1/n19-1423"}
    rec = out["doi:10.18653/v1/n19-1423"]
    assert rec is not None
    assert rec.source == "crossref"
    assert rec.identifier == "10.18653/V1/N19-1423"
    assert rec.doi == "10.18653/v1/n19-1423"
    assert rec.year == 2019
    assert rec.venue.startswith("Proceedings of the 2019 Conference")
    assert rec.authors[:2] == ["Jacob Devlin", "Ming-Wei Chang"]
    assert len(seen) == 1
    assert str(seen[0].url).startswith(
        "https://api.crossref.org/works/10.18653/v1/n19-1423"
    )
    assert "mailto" not in seen[0].url.params
    assert [(q.kind, q.query) for q in src.sent] == [("id", "10.18653/v1/n19-1423")]


def test_crossref_404_none() -> None:
    src, _ = make(lambda r: httpx.Response(404, text="Resource not found."))
    assert src.by_ids(["10.1/missing"], []) == {"doi:10.1/missing": None}


def test_crossref_mailto_param() -> None:
    src, seen = make(fixture("crossref_search.json"), mailto="me@example.org")
    src.by_title("Attention is all you need")
    assert seen[0].url.params["mailto"] == "me@example.org"
    assert seen[0].url.params["query.bibliographic"] == "Attention is all you need"
    assert seen[0].url.params["rows"] == "5"
    assert all("me@example.org" not in q.query for q in src.sent)


def test_crossref_mailto_env(monkeypatch: pytest.MonkeyPatch) -> None:
    def source() -> CrossrefSource:
        transport = httpx.MockTransport(fixture("crossref_search.json"))
        return CrossrefSource(cache=None, client=httpx.Client(transport=transport))

    monkeypatch.delenv("CHECKARR_MAILTO", raising=False)
    assert source()._mailto is None
    monkeypatch.setenv("CHECKARR_MAILTO", "env@example.org")
    assert source()._mailto == "env@example.org"


def test_crossref_title_tags_stripped() -> None:
    src, _ = make(fixture("crossref_work.json"))
    rec = src.by_ids(["10.18653/v1/n19-1423"], [])["doi:10.18653/v1/n19-1423"]
    assert rec is not None
    assert rec.title == (
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    )


def test_crossref_org_author() -> None:
    src, _ = make(fixture("crossref_work.json"))
    rec = src.by_ids(["10.18653/v1/n19-1423"], [])["doi:10.18653/v1/n19-1423"]
    assert rec is not None
    assert rec.authors[2] == "Google AI Language"


def test_crossref_search_records() -> None:
    src, _ = make(fixture("crossref_search.json"))
    first, second = src.by_title("Attention is all you need")
    assert first.venue == "NeurIPS 2017"
    assert first.doi == ""  # arXiv DOI dropped by extract_doi
    assert first.year == 2017
    assert second.title == "" and second.year == 2020


def test_crossref_mailto_not_in_cache_key(tmp_path: Path) -> None:
    from arrcheck.refs.cache import ResponseCache

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return fixture("crossref_search.json")(request)

    def build(mailto: str) -> CrossrefSource:
        return CrossrefSource(
            cache=ResponseCache(tmp_path),
            mailto=mailto,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep=lambda s: None,
        )

    with_mail = build("me@example.org")
    first = with_mail.by_title("Attention is all you need")
    assert seen[0].url.params["mailto"] == "me@example.org"
    without = build("")
    assert without.by_title("Attention is all you need") == first
    assert len(seen) == 1 and without.requests == 0


def test_crossref_prefix_registered() -> None:
    body = {"status": "ok", "message": {"prefix": "http://id.crossref.org/prefix/10.18653"}}
    src, seen = make(lambda r: httpx.Response(200, json=body))
    assert src.prefix_registered("10.18653") is True
    assert str(seen[0].url) == "https://api.crossref.org/prefixes/10.18653"
    assert [(q.kind, q.query) for q in src.sent] == [("id", "prefix:10.18653")]
    assert src.requests == 1


def test_crossref_prefix_not_registered() -> None:
    src, _ = make(lambda r: httpx.Response(404, text="Resource not found."))
    assert src.prefix_registered("10.5281") is False


def test_crossref_prefix_wrong_shape_is_no_answer(tmp_path: Path) -> None:
    # A 200 that is not a prefix record must not count as registered (that turns an
    # unresolved DOI into "does not exist") nor stick in the cache.
    from arrcheck.refs.cache import ResponseCache
    from arrcheck.refs.sources.base import SourceError

    src = CrossrefSource(
        cache=ResponseCache(tmp_path),
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"status": "error"})
            )
        ),
        sleep=lambda s: None,
    )
    with pytest.raises(SourceError) as info:
        src.prefix_registered("10.9999")
    assert info.value.kind == "bad_response"
    assert list(tmp_path.rglob("*.json")) == []


def test_crossref_prefix_cached(tmp_path: Path) -> None:
    from arrcheck.refs.cache import ResponseCache

    seen: list[httpx.Request] = []

    def build() -> CrossrefSource:
        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(404)

        return CrossrefSource(
            cache=ResponseCache(tmp_path),
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep=lambda s: None,
        )

    assert build().prefix_registered("10.5281") is False
    again = build()
    assert again.prefix_registered("10.5281") is False
    assert len(seen) == 1 and again.requests == 0
