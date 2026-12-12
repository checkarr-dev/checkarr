"""Tests for the cached, rate-limited HTTP source base."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from arrcheck import __version__
from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.model import SentQuery
from arrcheck.refs.sources.base import HttpSource, SourceError

URL = "https://api.example.org/search"
Q = SentQuery(source="dblp", kind="title", query="attention")


class FakeTime:
    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


class Dummy(HttpSource):
    name = "dblp"

    def fetch(self, params: dict[str, Any] | None = None) -> Any:
        return self._get_json(URL, params or {"q": "attention"}, sent=Q)


def make(
    handler, tmp_path: Path | None = None, interval: float = 1.0
) -> tuple[Dummy, FakeTime, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request, len(seen))

    ft = FakeTime()
    src = Dummy(
        cache=ResponseCache(tmp_path) if tmp_path else None,
        min_interval_s=interval,
        client=httpx.Client(transport=httpx.MockTransport(wrapped)),
        sleep=ft.sleep,
        clock=ft.clock,
    )
    return src, ft, seen


def test_throttle_spacing() -> None:
    src, ft, _ = make(lambda r, n: httpx.Response(200, json={"n": n}), interval=1.5)
    assert src.fetch() == {"n": 1}
    assert src.fetch({"q": "other"}) == {"n": 2}
    assert ft.sleeps == [pytest.approx(1.5)]
    assert src.requests == 2


def test_retry_after_honoured() -> None:
    def h(r: httpx.Request, n: int) -> httpx.Response:
        if n == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json={"ok": True})

    src, ft, _ = make(h)
    assert src.fetch() == {"ok": True}
    assert 7 in ft.sleeps
    assert src.requests == 2


def test_retry_after_http_date_ignored() -> None:
    def h(r: httpx.Request, n: int) -> httpx.Response:
        if n == 1:
            return httpx.Response(
                503, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
            )
        return httpx.Response(200, json={"ok": True})

    src, ft, _ = make(h, interval=0.0)
    assert src.fetch() == {"ok": True}
    assert ft.sleeps == [1]


def test_gives_up_after_3_retries() -> None:
    src, ft, seen = make(lambda r, n: httpx.Response(503), interval=0.0)
    with pytest.raises(SourceError) as exc:
        src.fetch()
    assert exc.value.kind == "http"
    assert len(seen) == 4
    assert src.requests == 4
    assert ft.sleeps == [1, 2, 4]


def test_rate_limited_kind() -> None:
    src, _, _ = make(lambda r, n: httpx.Response(429), interval=0.0)
    with pytest.raises(SourceError) as exc:
        src.fetch()
    assert exc.value.kind == "rate_limited"


def test_timeout_is_source_error() -> None:
    def h(r: httpx.Request, n: int) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=r)

    src, _, seen = make(h, interval=0.0)
    with pytest.raises(SourceError) as exc:
        src.fetch()
    assert exc.value.kind == "timeout"
    assert len(seen) == 4


def test_other_4xx_is_http_error_without_retry() -> None:
    src, _, seen = make(lambda r, n: httpx.Response(400), interval=0.0)
    with pytest.raises(SourceError) as exc:
        src.fetch()
    assert exc.value.kind == "http"
    assert len(seen) == 1


def test_bad_json_is_bad_response(tmp_path: Path) -> None:
    src, _, _ = make(lambda r, n: httpx.Response(200, text="<html>"), tmp_path)
    with pytest.raises(SourceError) as exc:
        src.fetch()
    assert exc.value.kind == "bad_response"
    assert list(tmp_path.rglob("*.json")) == []


def test_404_returns_none_and_is_cached(tmp_path: Path) -> None:
    src, _, seen = make(lambda r, n: httpx.Response(404), tmp_path)
    assert src.fetch() is None
    assert src.fetch() is None
    assert len(seen) == 1
    assert src.requests == 1


def test_cache_hit_no_request(tmp_path: Path) -> None:
    src, _, seen = make(lambda r, n: httpx.Response(200, json={"n": n}), tmp_path)
    assert src.fetch() == {"n": 1}
    before = src.requests
    assert src.fetch() == {"n": 1}
    assert src.requests == before == 1
    assert len(seen) == 1
    assert src.sent == [Q]  # the cache hit sent nothing


def test_errors_not_cached(tmp_path: Path) -> None:
    def h(r: httpx.Request, n: int) -> httpx.Response:
        return httpx.Response(500) if n <= 4 else httpx.Response(200, json={"ok": 1})

    src, _, seen = make(h, tmp_path, interval=0.0)
    with pytest.raises(SourceError):
        src.fetch()
    assert list(tmp_path.rglob("*.json")) == []
    assert src.fetch() == {"ok": 1}
    assert len(seen) == 5


def test_user_agent(monkeypatch) -> None:
    monkeypatch.delenv("CHECKARR_MAILTO", raising=False)
    src, _, seen = make(lambda r, n: httpx.Response(200, json={}))
    src.fetch()
    assert seen[0].headers["User-Agent"] == f"checkarr/{__version__}"
    monkeypatch.setenv("CHECKARR_MAILTO", "a@b.org")
    src, _, seen = make(lambda r, n: httpx.Response(200, json={}))
    src.fetch()
    assert seen[0].headers["User-Agent"] == f"checkarr/{__version__} (+mailto:a@b.org)"


class BrokenCache(ResponseCache):
    def get(self, key_parts):
        raise OSError("unreadable")

    def put(self, key_parts, value):
        raise OSError("read-only")


def test_cache_os_errors_do_not_fail_query(tmp_path: Path) -> None:
    src, _, _ = make(lambda r, n: httpx.Response(200, json={"ok": 1}))
    src._cache = BrokenCache(tmp_path)
    assert src.fetch() == {"ok": 1}


def test_retry_after_inf_ignored() -> None:
    def h(r: httpx.Request, n: int) -> httpx.Response:
        if n == 1:
            return httpx.Response(503, headers={"Retry-After": "inf"})
        return httpx.Response(200, json={"ok": True})

    src, ft, _ = make(h, interval=0.0)
    assert src.fetch() == {"ok": True}
    assert ft.sleeps == [1]


def test_retry_after_over_cap_is_rate_limited() -> None:
    src, ft, seen = make(
        lambda r, n: httpx.Response(429, headers={"Retry-After": "3600"}), interval=0.0
    )
    with pytest.raises(SourceError) as exc:
        src.fetch()
    assert exc.value.kind == "rate_limited"
    assert ft.sleeps == []
    assert len(seen) == 1


def test_unwrapped_cache_entry_is_miss(tmp_path: Path) -> None:
    src, _, seen = make(lambda r, n: httpx.Response(200, json={"n": n}), tmp_path)
    src.fetch()
    (file,) = list(tmp_path.rglob("*.json"))
    file.write_text('{"stored_at": 1e12, "value": "x"}', encoding="utf-8")
    assert src.fetch() == {"n": 2}
    assert len(seen) == 2


def test_extra_headers_sent_but_not_cached_or_logged(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    def build(key: str) -> Dummy:
        return Dummy(
            cache=ResponseCache(tmp_path),
            min_interval_s=0.0,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            headers={"x-api-key": key},
        )

    assert build("k1").fetch() == {"ok": True}
    assert seen[0].headers["x-api-key"] == "k1"
    second = build("k2")
    assert second.fetch() == {"ok": True}
    assert len(seen) == 1  # same cache entry regardless of the key
    assert all("k2" not in q.query for q in second.sent)


BOT_PAGE = (
    "<html><head><title>Making sure you&#39;re not a bot!</title></head>"
    "<body>Making sure you're not a bot!</body></html>"
)


@pytest.mark.parametrize("status", [202, 200])
def test_bot_check_page_is_blocked(tmp_path: Path, status: int) -> None:
    def handler(request: httpx.Request, n: int) -> httpx.Response:
        return httpx.Response(
            status, headers={"content-type": "text/html; charset=utf-8"}, text=BOT_PAGE
        )

    src, _, seen = make(handler, tmp_path)
    with pytest.raises(SourceError) as info:
        src.fetch()
    assert info.value.kind == "blocked"
    assert f"HTTP {status}" in str(info.value)
    assert "bot-check page" in str(info.value)
    assert src.requests == 1
    assert len(seen) == 1
    with pytest.raises(SourceError):
        src.fetch()  # not cached: asks again
    assert len(seen) == 2


def test_202_without_bot_check_is_blocked() -> None:
    src, _, _ = make(lambda r, n: httpx.Response(202, json={"queued": True}))
    with pytest.raises(SourceError) as info:
        src.fetch()
    assert info.value.kind == "blocked"


def test_broken_json_body_is_bad_response() -> None:
    def handler(request: httpx.Request, n: int) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "application/json"}, content=b"{broken"
        )

    src, _, _ = make(handler)
    with pytest.raises(SourceError) as info:
        src.fetch()
    assert info.value.kind == "bad_response"


class Validating(HttpSource):
    name = "arxiv"

    def text(self) -> Any:
        return self._get_text(URL, {"q": "a"}, sent=Q, parse=self._feed)

    def json(self) -> Any:
        return self._get_json(URL, {"q": "a"}, sent=Q, parse=lambda body: body["hits"])

    @staticmethod
    def _feed(text: str) -> str:
        if not text.startswith("<feed"):
            raise SourceError("bad_response", "not a feed")
        return text


def _validating(tmp_path: Path, responses: list[httpx.Response]) -> tuple[Validating, list]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return responses[len(seen) - 1]

    src = Validating(
        cache=ResponseCache(tmp_path),
        min_interval_s=0.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    return src, seen


def test_rejected_text_body_not_cached(tmp_path: Path) -> None:
    # A 200 page the parser rejects must not stick in the cache for later runs.
    bad = httpx.Response(200, headers={"content-type": "text/plain"}, text="oops")
    good = httpx.Response(200, headers={"content-type": "application/atom+xml"}, text="<feed/>")
    src, seen = _validating(tmp_path, [bad, good])
    with pytest.raises(SourceError) as info:
        src.text()
    assert info.value.kind == "bad_response"
    assert list(tmp_path.rglob("*.json")) == []
    again, _ = _validating(tmp_path, [good])
    assert again.text() == "<feed/>"
    assert again.requests == 1


def test_html_text_body_is_rate_limited_and_not_cached(tmp_path: Path) -> None:
    page = httpx.Response(200, headers={"content-type": "text/html"}, text="<html>")
    src, _ = _validating(tmp_path, [page])
    with pytest.raises(SourceError) as info:
        src.text()
    assert info.value.kind == "rate_limited"
    assert "blocked or challenge page" in str(info.value)
    assert list(tmp_path.rglob("*.json")) == []


def test_wrong_shape_json_not_cached(tmp_path: Path) -> None:
    src, seen = _validating(
        tmp_path,
        [httpx.Response(200, json={"error": "x"}), httpx.Response(200, json={"hits": [1]})],
    )
    with pytest.raises(SourceError) as info:
        src.json()
    assert info.value.kind == "bad_response"
    assert src.json() == [1]
    assert len(seen) == 2


def test_cached_body_parser_rejects_is_a_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    key = {
        "source": "arxiv",
        "method": "GET",
        "format": "text",
        "url": URL,
        "params": {"q": "a"},
        "body": None,
    }
    cache.put(key, {"value": "poisoned"})
    good = httpx.Response(200, headers={"content-type": "application/atom+xml"}, text="<feed/>")
    src, seen = _validating(tmp_path, [good])
    assert src.text() == "<feed/>"
    assert len(seen) == 1
