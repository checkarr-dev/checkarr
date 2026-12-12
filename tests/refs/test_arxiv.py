"""Tests for the arXiv source."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from arrcheck.refs.sources.arxiv import ArxivSource
from arrcheck.refs.sources.base import SourceError

FIX = Path(__file__).parent / "fixtures"
EMPTY_FEED = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'


def make(handler, sleep=lambda s: None, clock=None):
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    kwargs = {"clock": clock} if clock else {}
    src = ArxivSource(
        cache=None,
        client=httpx.Client(transport=httpx.MockTransport(wrapped)),
        sleep=sleep,
        **kwargs,
    )
    return src, seen


def entries(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=(FIX / "arxiv_entries.xml").read_text("utf-8"))


def test_arxiv_id_list_chunks_100() -> None:
    src, seen = make(lambda r: httpx.Response(200, text=EMPTY_FEED))
    ids = [f"2101.{i:05d}" for i in range(150)]
    out = src.by_ids(["10.1/ignored"], ids)
    assert len(seen) == 2
    assert [len(r.url.params["id_list"].split(",")) for r in seen] == [100, 50]
    assert [r.url.params["max_results"] for r in seen] == ["100", "50"]
    assert str(seen[0].url).startswith("https://export.arxiv.org/api/query")
    assert set(out) == {f"arxiv:{i}" for i in ids}
    assert all(v is None for v in out.values())


def test_arxiv_missing_id_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["id_list"].split(",")
        if "bad.id" in ids:
            return httpx.Response(200, text=(FIX / "arxiv_error.xml").read_text("utf-8"))
        if ids == ["9999.99999"]:
            return httpx.Response(200, text=EMPTY_FEED)
        return entries(request)

    src, seen = make(handler)
    out = src.by_ids([], ["2303.08774", "9999.99999", "bad.id"])
    assert out["arxiv:9999.99999"] is None
    assert out["arxiv:bad.id"] is None
    rec = out["arxiv:2303.08774"]
    assert rec is not None and rec.arxiv_id == "2303.08774"
    assert [r.url.params["id_list"] for r in seen] == [
        "2303.08774,9999.99999,bad.id",
        "2303.08774",
        "9999.99999",
        "bad.id",
    ]
    assert src.requests == 4


def test_arxiv_old_style_id_round_trip() -> None:
    src, _ = make(
        lambda r: httpx.Response(200, text=(FIX / "arxiv_oldstyle.xml").read_text("utf-8"))
    )
    rec = src.by_ids([], ["cs/0601001"])["arxiv:cs/0601001"]
    assert rec is not None
    assert rec.arxiv_id == "cs/0601001"
    assert rec.title == "An Old-Style Paper"


def test_arxiv_version_stripped() -> None:
    src, _ = make(entries)
    rec = src.by_ids([], ["2303.08774"])["arxiv:2303.08774"]
    assert rec is not None
    assert rec.arxiv_id == "2303.08774"
    assert rec.identifier == "2303.08774"
    assert rec.title == "GPT-4 Technical Report"
    assert rec.year == 2023
    assert rec.venue == "arXiv"
    assert rec.doi == "10.1000/gpt4"
    assert rec.authors == ["OpenAI"]
    assert rec.source == "arxiv"


def _feed(*entries: tuple[str, list[str]]) -> str:
    body = "".join(
        f"<entry><id>http://arxiv.org/abs/{id_}</id><title>Self-Consistency</title>"
        "<published>2022-03-21T17:48:52Z</published>"
        + "".join(f"<author><name>{a}</name></author>" for a in authors)
        + "</entry>"
        for id_, authors in entries
    )
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'


def test_arxiv_older_versions_v1_and_latest_earlier_ones(tmp_path: Path) -> None:
    from arrcheck.refs.cache import ResponseCache

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        ids = request.url.params["id_list"].split(",")
        if ids == ["2203.11171", "1810.04805"]:
            return httpx.Response(
                200, text=_feed(("2203.11171v8", ["A", "B", "C"]), ("1810.04805v1", ["D"]))
            )
        return httpx.Response(200, text=_feed(*((i, ["A", "B"]) for i in ids)))

    def source() -> ArxivSource:
        return ArxivSource(
            cache=ResponseCache(tmp_path),
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep=lambda s: None,
        )

    src = source()
    out = src.older_versions(["2203.11171", "1810.04805"])
    assert [r.url.params["id_list"] for r in seen] == [
        "2203.11171,1810.04805",
        "2203.11171v1,2203.11171v4,2203.11171v5,2203.11171v6,2203.11171v7",
    ]
    assert out["1810.04805"] == []
    older = out["2203.11171"]
    assert [r.identifier for r in older] == [
        "2203.11171v1",
        "2203.11171v4",
        "2203.11171v5",
        "2203.11171v6",
        "2203.11171v7",
    ]
    assert older[0].arxiv_id == "2203.11171"
    assert older[0].authors == ["A", "B"]
    assert older[0].url == "https://arxiv.org/abs/2203.11171v1"
    assert [q.query for q in src.sent][:3] == ["2203.11171", "1810.04805", "2203.11171v1"]
    assert all(q.kind == "id" for q in src.sent)

    # A second run answers from the cache.
    again = source()
    assert again.older_versions(["2203.11171", "1810.04805"]) == out
    assert len(seen) == 2 and again.sent == []


def test_arxiv_journal_ref_extra_record() -> None:
    src, seen = make(entries)
    recs = src.by_title("BERT: Pre-training, of \"Deep\" Transformers")
    assert seen[0].url.params["search_query"] == (
        'ti:"BERT Pre training of Deep Transformers"'
    )
    assert seen[0].url.params["max_results"] == "5"
    ids = [r.identifier for r in recs]
    assert ids == ["2303.08774", "1810.04805", "1810.04805#journal_ref"]
    extra = recs[2]
    assert extra.source == "arxiv"
    assert extra.venue == "Proceedings of NAACL-HLT 2019, pages 4171-4186"
    assert extra.year == 2019
    assert extra.arxiv_id == "1810.04805"
    by_id = src.by_ids([], ["1810.04805"])["arxiv:1810.04805"]
    assert by_id is not None and by_id.venue == "arXiv"


def _search_feed(total: int, *titles: str) -> str:
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/2401.0000{i}v1</id>"
        f"<published>2024-01-01T00:00:00Z</published><title>{t}</title>"
        "<author><name>Ann Lee</name></author></entry>"
        for i, t in enumerate(titles, start=1)
    )
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
        f"<opensearch:totalResults>{total}</opensearch:totalResults>{entries}</feed>"
    )


def test_arxiv_titles_searched_in_one_batch() -> None:
    body = _search_feed(2, "Attention Is All You Need", "Deep Residual Learning for Image Recognition")
    src, seen = make(lambda r: httpx.Response(200, text=body))
    titles = ["Attention is all you need", "Deep residual learning: for image recognitions", "Unknown work"]
    src.prefetch_titles(titles)
    [request] = seen
    assert request.url.params["search_query"] == (
        'ti:"Attention is all you need" OR ti:"Deep residual learning for image recognitions"'
        ' OR ti:"Unknown work"'
    )
    assert request.url.params["max_results"] == "100"
    assert [r.title for r in src.by_title(titles[0])] == ["Attention Is All You Need"]
    assert [r.title for r in src.by_title(titles[1])] == ["Deep Residual Learning for Image Recognition"]
    assert src.by_title(titles[2]) == []
    assert len(seen) == 1  # answered from the batch
    assert [(q.kind, q.query) for q in src.sent] == [("title", t) for t in titles]


def test_arxiv_batch_answers_titles_with_stop_words_and_other_word_forms() -> None:
    # arXiv's phrase search skips stop words and matches stems: both cited
    # titles below find their paper with a single search, so the batch must too.
    body = _search_feed(2, "Attention Is All You Need", "Deep Residual Learning for Image Recognition")
    src, seen = make(lambda r: httpx.Response(200, text=body))
    titles = [
        "The attention is all you need",
        "Deep residual learned for image recognition",
        "Graph neural networks for parsing",
    ]
    src.prefetch_titles(titles)
    assert [r.title for r in src.by_title(titles[0])] == ["Attention Is All You Need"]
    assert [r.title for r in src.by_title(titles[1])] == ["Deep Residual Learning for Image Recognition"]
    assert src.by_title(titles[2]) == []
    assert len(seen) == 1


def test_arxiv_batch_title_of_stop_words_only_needs_them() -> None:
    body = _search_feed(2, "It", "Graph Neural Networks")
    src, _ = make(lambda r: httpx.Response(200, text=body))
    src.prefetch_titles(["It"])
    assert [r.title for r in src.by_title("It")] == ["It"]


def test_arxiv_batch_with_more_matches_than_returned_falls_back_to_single_searches() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if " OR " in request.url.params["search_query"]:
            return httpx.Response(200, text=_search_feed(500, "Attention Is All You Need"))
        return httpx.Response(200, text=_search_feed(1, "Attention Is All You Need"))

    src, seen = make(handler)
    src.prefetch_titles(["Attention is all you need", "Other title"])
    assert [r.title for r in src.by_title("Attention is all you need")] == ["Attention Is All You Need"]
    assert seen[1].url.params["search_query"] == 'ti:"Attention is all you need"'
    assert len(seen) == 2


def test_arxiv_author_words_search_query() -> None:
    src, seen = make(lambda r: httpx.Response(200, text=EMPTY_FEED))
    assert src.by_author_words("Attention is naturally sparse with gaussian distributed input", "Dí Martino") == []
    query = "au:di_martino AND all:distributed AND all:attention AND all:naturally AND all:gaussian"
    assert seen[0].url.params["search_query"] == query
    # The log shows what was sent: the surname and four title words.
    assert [(q.kind, q.query) for q in src.sent] == [("title+surname", query)]


@pytest.mark.parametrize(
    ("journal_ref", "year"),
    [
        (
            (
                "Proceedings of the 37th International Conference on Machine Learning, "
                "PMLR 119:5156-5165, 2020"
            ),
            2020,
        ),
        ("ECCV 2014, LNCS 8689, pp. 818-833, 2014", 2014),
        ("Some Journal 12:3456-3478", None),
    ],
)
def test_arxiv_journal_ref_year(journal_ref: str, year: int | None) -> None:
    feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:arxiv="http://arxiv.org/schemas/atom"><entry>'
        "<id>http://arxiv.org/abs/2002.05709v1</id><title>T</title>"
        f"<arxiv:journal_ref>{journal_ref}</arxiv:journal_ref></entry></feed>"
    )
    src, _ = make(lambda r: httpx.Response(200, text=feed))
    _, extra = src.by_title("T")
    assert extra.year == year


def test_arxiv_bad_xml() -> None:
    src, _ = make(lambda r: httpx.Response(200, text="<feed"))
    with pytest.raises(SourceError) as exc:
        src.by_title("anything")
    assert exc.value.kind == "bad_response"


def test_arxiv_interval_3s() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    src, _ = make(entries, sleep=sleep, clock=lambda: now[0])
    src.by_title("first")
    src.by_title("second")
    assert sleeps == [3.0]


def test_arxiv_title_search_error_feed_fails_and_is_not_cached(tmp_path: Path) -> None:
    from arrcheck.refs.cache import ResponseCache

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=(FIX / "arxiv_error.xml").read_text("utf-8"))

    def source() -> ArxivSource:
        return ArxivSource(
            cache=ResponseCache(tmp_path),
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep=lambda s: None,
        )

    with pytest.raises(SourceError) as info:
        source().by_title("Attention is all you need")
    assert info.value.kind == "bad_response"
    with pytest.raises(SourceError):
        source().by_title("Attention is all you need")
    assert len(seen) == 2
