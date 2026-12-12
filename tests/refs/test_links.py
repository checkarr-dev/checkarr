"""Tests for opening the links that web-page references cite."""

from __future__ import annotations

import socket
from pathlib import Path

import httpx
import pytest

from arrcheck import __version__
from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.links import LinkCheck, LinkChecker, _PinnedTransport
from arrcheck.refs.model import SentQuery

TITLE = "Scaling laws for sparse experts"
URL = "https://smith-lab.github.io/moe"
FILLER = " ".join(f"word{i}" for i in range(80))
HTML = "text/html; charset=utf-8"


def page(title: str, body: str = FILLER) -> str:
    return (
        f"<html><head><title>{title}</title><script>var scaling = 1;</script>"
        f"</head><body><p>{body}</p></body></html>"
    )


class FakeTime:
    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def public(host: str) -> list[str]:
    return ["93.184.216.34"]


def checker(handler, cache: ResponseCache | None = None, time: FakeTime | None = None, resolve=public):
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    time = time or FakeTime()
    links = LinkChecker(
        cache=cache,
        client=httpx.Client(transport=httpx.MockTransport(record), follow_redirects=True),
        sleep=time.sleep,
        clock=time.clock,
        resolve=resolve,
    )
    return links, seen


def respond(status: int = 200, text: str = "", content_type: str = HTML):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=text, headers={"content-type": content_type})

    return handler


def fail_with(error: OSError):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(str(error), request=request) from error

    return handler


def test_page_mentioning_the_title(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHECKARR_MAILTO", "me@example.org")
    links, seen = checker(respond(text=page("Scaling Laws for Sparse Experts | Smith Lab")))
    assert links.check(URL, TITLE) == LinkCheck(
        verdict="mentions_title",
        sent=[SentQuery(source="web", kind="url", query=URL)],
    )
    assert [r.method for r in seen] == ["HEAD", "GET"]
    # The cited site sees no contact address.
    assert [r.headers["user-agent"] for r in seen] == [f"checkarr/{__version__}"] * 2
    assert links.requests == 2
    assert links.sent == [SentQuery(source="web", kind="url", query=URL)]


def test_title_words_split_or_joined_on_the_page() -> None:
    links, _ = checker(respond(text=page("Notion", "Deep Scaler surpassing o1 " + FILLER)))
    assert links.check(URL, "Deepscaler: Surpassing o1").verdict == "mentions_title"


@pytest.mark.parametrize(
    "html",
    [
        # The title in og:title or the first heading of an otherwise blank head.
        f'<html><head><title>Home</title><meta property="og:title" content="{TITLE}"></head>'
        f"<body><p>{FILLER}</p></body></html>",
        f"<html><head><title>Home</title></head><body><h1>{TITLE}</h1><p>{FILLER}</p></body></html>",
        # Plural and singular forms count as one word.
        page("Scaling law for sparse expert"),
    ],
)
def test_title_found_in_page_title_fields(html: str) -> None:
    links, _ = checker(respond(text=html))
    assert links.check(URL, TITLE).verdict == "mentions_title"


def test_title_far_down_the_page_does_not_count() -> None:
    # A long page names any words somewhere: only its opening text counts.
    body = " ".join([FILLER] * 4) + f" {TITLE}"
    links, _ = checker(respond(text=page("Smith Lab", body)))
    assert links.check(URL, TITLE).verdict == "unrelated"


def test_most_but_not_enough_title_words_is_unchecked() -> None:
    links, _ = checker(respond(text=page("Scaling laws for sparse models", FILLER)))
    result = links.check(URL, TITLE)
    assert (result.verdict, result.reason) == ("unchecked", "it mentions 3 of 4 title words")


def test_words_from_the_url_query_do_not_count() -> None:
    # The page may echo its query: words from it count neither way.
    url = f"{URL}?ref=scaling-laws-sparse-experts"
    links, _ = checker(respond(text=page("Scaling laws for sparse experts")))
    result = links.check(url, TITLE)
    assert (result.verdict, result.reason) == ("unchecked", "the link's query holds title words")
    links, _ = checker(respond(text=page("Scaling laws for sparse experts")))
    result = links.check(f"{URL}?ref=scaling-laws", TITLE)
    assert (result.verdict, result.reason) == ("unchecked", "the link's query holds title words")
    links, _ = checker(respond(text=page("Unrelated page")))
    assert links.check(f"{URL}?ref=sparse", TITLE).verdict == "unchecked"


def test_share_parameters_are_not_searches() -> None:
    links, seen = checker(respond(text=page(TITLE)))
    assert links.check(f"{URL}?s=20", TITLE).verdict == "mentions_title"
    assert len(seen) == 2


@pytest.mark.parametrize(
    ("html", "verdict"),
    [
        (page("Gemini | Google", FILLER + " Gemini"), "mentions_title"),
        (page("Our news", "Gemini " + FILLER), "unchecked"),
        (page("Our news", FILLER), "unchecked"),
    ],
)
def test_one_word_titles_must_be_the_page_title(html: str, verdict: str) -> None:
    links, _ = checker(respond(text=html))
    assert links.check(URL, "Gemini").verdict == verdict


@pytest.mark.parametrize(
    "url",
    [
        "https://www.google.com/search?q=scaling+laws",
        "https://scholar.google.com/scholar?hl=en&q=scaling",
        "https://www.bing.com/search?q=scaling+laws",
        "https://duckduckgo.com/?q=scaling+laws",
        "https://github.com/search?type=repositories",
        "https://en.wikipedia.org/wiki/Special:Search/Scaling_laws",
        "https://huggingface.co/models?search=scaling",
        "https://example.org/find?query=scaling",
    ],
)
def test_search_pages_are_not_opened(url: str) -> None:
    links, seen = checker(respond(text=page(TITLE)))
    assert links.check(url, TITLE) == LinkCheck("unchecked", "a search page")
    assert seen == []
    assert links.sent == []


@pytest.mark.parametrize(
    ("handler", "reason"),
    [
        (fail_with(socket.gaierror(socket.EAI_NONAME, "Name or service not known")), "no such host"),
        (fail_with(ConnectionRefusedError(111, "Connection refused")), "connection refused"),
        (respond(404), "HTTP 404"),
        (respond(410), "HTTP 410"),
    ],
)
def test_dead_links(handler, reason: str) -> None:
    links, _ = checker(handler)
    result = links.check(URL, TITLE)
    assert (result.verdict, result.reason) == ("dead", reason)


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/jdoe/amc23",
        "https://huggingface.co/datasets/jdoe/amc23",
        "https://huggingface.co/spaces/jdoe/amc23/",
    ],
)
def test_hugging_face_hides_missing_repositories_behind_401(url: str) -> None:
    links, _ = checker(respond(401))
    result = links.check(url, TITLE)
    assert (result.verdict, result.reason) == ("dead", "HTTP 401: no such Hugging Face repository")
    # Elsewhere a 401 says nothing about the page.
    links, _ = checker(respond(401))
    assert links.check(URL, TITLE).verdict == "unchecked"


def test_unrelated_page() -> None:
    links, _ = checker(respond(text=page("Smith Lab", "Our group studies proteins. " + FILLER)))
    result = links.check(URL, TITLE)
    assert result.verdict == "unrelated"
    assert result.reason == "it mentions 0 of 4 title words"


@pytest.mark.parametrize(
    ("handler", "reason"),
    [
        (respond(403), "HTTP 403"),
        (respond(429), "HTTP 429"),
        (respond(503), "HTTP 503"),
        (fail_with(socket.gaierror(socket.EAI_AGAIN, "Temporary failure")), "network error"),
        (respond(text=page("Just a moment...")), "bot check"),
        # Rendered by JavaScript: no text to compare.
        (respond(text=page("Notion", "")), "the page has no text without JavaScript"),
        (respond(text="PK\x03\x04", content_type="application/zip"), "it serves application/zip"),
    ],
)
def test_unchecked_links(handler, reason: str) -> None:
    links, _ = checker(handler)
    result = links.check(URL, TITLE)
    assert (result.verdict, result.reason) == ("unchecked", reason)


@pytest.mark.parametrize("url", ["https://xn--zz.com/x", "https://xn--a/x", "https://[::1/x"])
def test_malformed_hosts_are_unchecked(url: str) -> None:
    # httpx raises the IDNA codec's UnicodeError for some hosts.
    links, _ = checker(respond(text=page(TITLE)))
    result = links.check(url, TITLE)
    assert (result.verdict, result.reason) == ("unchecked", "invalid link")


def test_timeout_is_unchecked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    links, _ = checker(handler)
    assert links.check(URL, TITLE) == LinkCheck(
        verdict="unchecked",
        reason="timeout",
        sent=[SentQuery(source="web", kind="url", query=URL)],
    )


def test_non_page_skips_the_download() -> None:
    links, seen = checker(respond(content_type="application/octet-stream"))
    assert links.check(URL, TITLE).verdict == "unchecked"
    assert [r.method for r in seen] == ["HEAD"]


def test_head_refused_still_gets() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(405)
        return httpx.Response(200, text=page(TITLE), headers={"content-type": HTML})

    links, seen = checker(handler)
    assert links.check(URL, TITLE).verdict == "mentions_title"
    assert [r.method for r in seen] == ["HEAD", "GET"]


def test_cached_pages_send_nothing(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    links, _ = checker(respond(text=page(TITLE)), cache)
    assert links.check(URL, TITLE).verdict == "mentions_title"
    again, seen = checker(respond(500), cache)
    assert again.check(URL, TITLE) == LinkCheck(verdict="mentions_title")
    assert seen == []
    assert again.sent == []


def test_failures_are_not_cached(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    links, _ = checker(respond(503), cache)
    assert links.check(URL, TITLE).verdict == "unchecked"
    again, _ = checker(respond(text=page(TITLE)), cache)
    assert again.check(URL, TITLE).verdict == "mentions_title"


@pytest.mark.parametrize(
    "first",
    [
        fail_with(socket.gaierror(socket.EAI_NONAME, "Name or service not known")),
        fail_with(ConnectionRefusedError(111, "Connection refused")),
        respond(401),
    ],
)
def test_only_http_dead_answers_are_cached(tmp_path: Path, first) -> None:
    # A host down today may be back tomorrow; a 404 stays a 404.
    cache = ResponseCache(tmp_path)
    links, _ = checker(first, cache)
    links.check("https://huggingface.co/smith/moe", TITLE)
    again, _ = checker(respond(text=page(TITLE)), cache)
    assert again.check("https://huggingface.co/smith/moe", TITLE).verdict == "mentions_title"

    links, _ = checker(respond(404), cache)
    assert links.check(URL, TITLE).verdict == "dead"
    again, seen = checker(respond(text=page(TITLE)), cache)
    assert again.check(URL, TITLE) == LinkCheck("dead", "HTTP 404")
    assert seen == []


def test_one_fetch_per_url_in_a_run() -> None:
    links, seen = checker(respond(text=page(TITLE)))
    links.check(URL, TITLE)
    assert links.check(URL, "Another title").sent == []
    assert len(seen) == 2


def test_requests_to_one_host_are_throttled() -> None:
    time = FakeTime()
    links, _ = checker(respond(text=page(TITLE)), time=time)
    links.check("https://a.example/1", TITLE)
    assert time.sleeps == [1.0]  # between the HEAD and the GET
    links.check("https://b.example/1", TITLE)
    assert time.sleeps == [1.0, 1.0]  # another host: its HEAD did not wait
    links.check("https://a.example/2", TITLE)
    assert len(time.sleeps) == 3  # a second has passed since a.example: only the GET waits


def redirect(to: str, status: int = 301) -> httpx.Response:
    return httpx.Response(status, headers={"location": to})


def test_redirects_are_followed_hop_by_hop() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "a.example":
            return redirect("https://b.example/page")
        return httpx.Response(200, text=page(TITLE), headers={"content-type": HTML})

    time = FakeTime()
    links, seen = checker(handler, time=time)
    result = links.check("https://a.example/x", TITLE)
    assert result.verdict == "mentions_title"
    assert [(r.method, str(r.url)) for r in seen] == [
        ("HEAD", "https://a.example/x"),
        ("HEAD", "https://b.example/page"),
        ("GET", "https://a.example/x"),
        ("GET", "https://b.example/page"),
    ]
    assert result.sent == [
        SentQuery(source="web", kind="url", query="https://a.example/x"),
        SentQuery(source="web", kind="url", query="https://b.example/page"),
    ]
    assert links.sent == result.sent
    assert links.requests == 4
    # Each hop waits for its own host: the GET to a.example waited a second
    # after its HEAD, after which b.example's second had passed too.
    assert time.sleeps == [1.0]


def test_redirect_loops_stop() -> None:
    links, seen = checker(lambda request: redirect(str(request.url)))
    result = links.check(URL, TITLE)
    assert (result.verdict, result.reason) == ("unchecked", "too many redirects")
    assert len(seen) == 6  # HEAD only: the request and five redirects


@pytest.mark.parametrize(
    ("url", "addresses"),
    [
        ("http://localhost/admin", ["127.0.0.1"]),
        ("http://127.0.0.1/admin", ["127.0.0.1"]),
        ("http://[::1]/admin", ["::1"]),
        ("http://169.254.169.254/latest/meta-data", ["169.254.169.254"]),
        ("https://intranet.example/x", ["192.168.1.2"]),
        ("https://intranet.example/x", ["93.184.216.34", "10.0.0.5"]),
        ("https://intranet.example/x", ["::ffff:10.0.0.5"]),
        ("https://multicast.example/x", ["224.0.0.1"]),
        ("https://reserved.example/x", ["240.0.0.1"]),
        ("https://nowhere.example/x", ["0.0.0.0"]),
        ("https://cgnat.example/x", ["100.64.0.1"]),
        ("https://cloud.example/x", ["100.100.100.200"]),
        ("https://cloud.example/x", ["::ffff:100.100.100.200"]),
    ],
)
def test_local_addresses_are_not_opened(url: str, addresses: list[str]) -> None:
    links, seen = checker(respond(text=page(TITLE)), resolve=lambda host: addresses)
    result = links.check(url, TITLE)
    assert result == LinkCheck("unchecked", "it points to a local or private address")
    assert seen == []
    assert links.sent == []


def test_redirects_to_local_addresses_are_not_followed() -> None:
    def resolve(host: str) -> list[str]:
        return ["127.0.0.1"] if host == "inside.example" else ["93.184.216.34"]

    links, seen = checker(lambda request: redirect("http://inside.example/admin"), resolve=resolve)
    result = links.check(URL, TITLE)
    assert (result.verdict, result.reason) == ("unchecked", "it points to a local or private address")
    assert [r.url.host for r in seen] == ["smith-lab.github.io"]
    assert result.sent == [SentQuery(source="web", kind="url", query=URL)]


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("ftp://smith-lab.github.io/moe", "only http and https links are opened"),
        ("file:///etc/passwd", "only http and https links are opened"),
        ("https://smith-lab.github.io:8080/moe", "it names a port other than 80 or 443"),
        ("http://smith-lab.github.io:22/moe", "it names a port other than 80 or 443"),
    ],
)
def test_other_schemes_and_ports_are_not_opened(url: str, reason: str) -> None:
    links, seen = checker(respond(text=page(TITLE)))
    assert links.check(url, TITLE) == LinkCheck("unchecked", reason)
    assert seen == []


def test_unresolvable_host_is_dead_without_a_request() -> None:
    def resolve(host: str) -> list[str]:
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    links, seen = checker(respond(text=page(TITLE)), resolve=resolve)
    assert links.check(URL, TITLE) == LinkCheck("dead", "no such host")
    assert seen == []


def test_slow_download_stops_at_the_deadline() -> None:
    time = FakeTime()

    def chunks():
        for _ in range(10):
            time.t += 4
            yield b"<p>" + FILLER.encode() + b"</p>"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-type": HTML})
        return httpx.Response(200, content=chunks(), headers={"content-type": HTML})

    links, _ = checker(handler, time=time)
    result = links.check(URL, TITLE)
    assert (result.verdict, result.reason) == ("unchecked", "timeout")


def test_deadline_covers_every_hop() -> None:
    # A slow HEAD and a redirect leave the GET only what remains of 10 s.
    time = FakeTime()
    timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        time.t += 6
        if request.url.path == "/moe":
            return redirect("https://smith-lab.github.io/moe/")
        return httpx.Response(200, text=page(TITLE), headers={"content-type": HTML})

    links, seen = checker(handler, time=time)
    result = links.check(URL, TITLE)
    assert (result.verdict, result.reason) == ("unchecked", "timeout")
    assert [r.method for r in seen] == ["HEAD", "HEAD"]
    assert timeouts[0] == pytest.approx(10.0)
    assert timeouts[1] == pytest.approx(4.0)


def test_host_without_a_dot_is_an_invalid_link() -> None:
    def resolve(host: str) -> list[str]:
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    links, seen = checker(respond(text=page(TITLE)), resolve=resolve)
    assert links.check("https://suno/song", TITLE) == LinkCheck("unchecked", "invalid link")
    assert seen == []


@pytest.mark.parametrize(("address", "host"), [("93.184.216.34", "93.184.216.34"), ("2606:2800::1", "[2606:2800::1]")])
def test_connection_goes_to_the_checked_address(address: str, host: str) -> None:
    # A second DNS answer (rebinding to a local address) is never used.
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=page(TITLE), headers={"content-type": HTML})

    links = LinkChecker(
        cache=None,
        client=httpx.Client(transport=_PinnedTransport(httpx.MockTransport(record))),
        resolve=lambda name: [address],
        sleep=lambda s: None,
    )
    assert links.check(URL, TITLE).verdict == "mentions_title"
    assert {str(r.url) for r in seen} == {f"https://{host}/moe"}
    assert {r.headers["host"] for r in seen} == {"smith-lab.github.io"}
    assert {r.extensions["sni_hostname"] for r in seen} == {"smith-lab.github.io"}


def test_throttle_holds_across_threads() -> None:
    # Sleeps that overlap in other threads leave the clock where it was:
    # each request still waits for its own slot.
    class FrozenTime(FakeTime):
        def sleep(self, s: float) -> None:
            self.sleeps.append(s)

    time = FrozenTime()
    links, _ = checker(respond(text=page(TITLE)), time=time)
    links.check(URL, TITLE)
    links.check(f"{URL}/other", TITLE)
    assert time.sleeps == [1.0, 2.0, 3.0]


def test_page_cut_short_is_too_large_not_unrelated() -> None:
    big = page("Another page", "filler " * 1_000_000)
    links, _ = checker(respond(text=big))
    assert links.check(URL, TITLE) == LinkCheck(
        "unchecked", "too large", [SentQuery(source="web", kind="url", query=URL)]
    )


def _pdf_bytes(text: str) -> bytes:
    import pymupdf

    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), text)
        return doc.tobytes()


@pytest.mark.parametrize(
    ("body", "result"),
    [
        (_pdf_bytes(TITLE), ("mentions_title", "")),
        (b"%PDF-1.7\n" + b"x" * 2_000_000, ("unchecked", "too large")),
        # A long PDF whose opening bytes hold no readable text, e.g. its
        # text objects sit past the first 2 MB.
        (_pdf_bytes("") + b"%" * 2_000_000, ("unchecked", "too large")),
    ],
)
def test_pdfs_are_read_from_their_first_bytes(body: bytes, result: tuple[str, str]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-type": "application/pdf"})
        start, end = map(int, request.headers["range"].removeprefix("bytes=").split("-"))
        return httpx.Response(206, content=body[start : end + 1], headers={"content-type": "application/pdf"})

    links, seen = checker(handler)
    check = links.check(URL, TITLE)
    assert (check.verdict, check.reason) == result
    assert seen[-1].headers["range"] == "bytes=0-1999999"


def test_dead_links_are_cached_for_a_week(tmp_path: Path) -> None:
    now = [1_000_000.0]
    links, _ = checker(respond(404), ResponseCache(tmp_path, now=lambda: now[0]))
    assert links.check(URL, TITLE).verdict == "dead"
    links, _ = checker(respond(text=page(TITLE)), ResponseCache(tmp_path, now=lambda: now[0]))
    assert links.check(f"{URL}/x", TITLE).verdict == "mentions_title"
    now[0] += 6 * 86400
    again, seen = checker(respond(text=page(TITLE)), ResponseCache(tmp_path, now=lambda: now[0]))
    assert again.check(URL, TITLE).verdict == "dead"
    assert again.check(f"{URL}/x", TITLE).verdict == "mentions_title"
    assert seen == []
    now[0] += 2 * 86400
    again, _ = checker(respond(text=page(TITLE)), ResponseCache(tmp_path, now=lambda: now[0]))
    assert again.check(URL, TITLE).verdict == "mentions_title"
