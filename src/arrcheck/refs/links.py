"""Open the link a web-page reference cites and check that the page exists.

A reference to a web page, model or software is not in scholarly databases,
so a made-up one would otherwise pass unchecked. Its link is fetched once
(HEAD, then GET for pages): a dead link, or a page whose title and opening
text do not mention the cited title, is evidence that the reference does not
exist. Search pages are not opened: they echo whatever was searched for.
"""

from __future__ import annotations

import errno
import ipaddress
import re
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from itertools import pairwise
from typing import Any, Protocol
from urllib.parse import SplitResult, parse_qsl, unquote, unquote_plus, urlsplit

import httpx
import pymupdf

from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.compare import STOPWORDS, word_forms
from arrcheck.refs.model import LinkVerdict, SentQuery
from arrcheck.refs.normalize import title_tokens
from arrcheck.refs.sources.base import user_agent

_TIMEOUT_S = 10.0
# All requests for one link, redirects and download included.
_DEADLINE_S = 10.0
_MAX_REDIRECTS = 5
_REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})
_MIN_INTERVAL_S = 1.0
_MAX_BYTES = 5_000_000
# A PDF's first pages: its opening bytes, asked for with a Range header.
_PDF_BYTES = 2_000_000
# Words of opening text compared with the cited title: any long page names
# most title words somewhere further down.
_LEAD_WORDS = 300
# A page with fewer words of text than this is drawn by JavaScript: a title
# missing from it says nothing.
_MIN_BODY_WORDS = 50
_DEAD_STATUS = frozenset({404, 410})
_DEAD_REASONS = frozenset(f"HTTP {status}" for status in _DEAD_STATUS)
# A dead link may come back (a site moved, a repository made public).
_DEAD_TTL_DAYS = 7.0
_PDF_PAGES = 5
_TEXT_TYPES = ("text/", "application/xhtml", "application/xml", "application/json")
_BOT_TITLES = ("just a moment", "attention required", "making sure you're not a bot", "captcha")
# Meta tags whose content is the page's title.
_TITLE_META = frozenset({"og:title"})
# Query parameters of a search, and the hosts of search engines.
_SEARCH_PARAMS = frozenset({"q", "query", "search", "search_query", "searchterm"})
_SEARCH_HOST_RE = re.compile(
    r"^(?:www\.|scholar\.)?(?:google\.(?:com|[a-z]{2}|co\.[a-z]{2}|com\.[a-z]{2})"
    r"|bing\.com|duckduckgo\.com)$"
)
# Hugging Face answers 401, not 404, for a repository that does not exist.
_HF_REPO_RE = re.compile(r"^/(?:(?:datasets|spaces)/)?[^/]+/[^/]+(?:/.*)?$")
_TOO_LARGE = {"kind": "failed", "reason": "too large"}
_FINAL_FAILURES = (
    {"kind": "failed", "reason": "timeout"},
    {"kind": "failed", "reason": "too many redirects"},
)
# Request extension naming the checked address to connect to.
_ADDRESS = "arrcheck_address"
_SKIPPED_TAGS = frozenset({"script", "style", "noscript", "template"})
_NO_HOST = {socket.EAI_NONAME, getattr(socket, "EAI_NODATA", socket.EAI_NONAME)}


@dataclass(frozen=True)
class LinkCheck:
    """What the link showed; ``sent`` lists the URL if a request went out."""

    verdict: LinkVerdict
    reason: str = ""
    sent: list[SentQuery] = field(default_factory=list)


class Links(Protocol):
    """What reference verification needs from a link checker."""

    def check(self, url: str, title: str) -> LinkCheck: ...

    @property
    def requests(self) -> int: ...

    @property
    def sent(self) -> list[SentQuery]: ...


class _Text(HTMLParser):
    """The page's titles (title tag, og:title, first h1) and visible text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: list[str] = []
        self.titles: list[str] = []
        self.body: list[str] = []
        self._skip = 0
        self._in_title = False
        self._h1 = 0  # 1 inside the first h1, 2 after it

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIPPED_TAGS:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "h1" and self._h1 == 0:
            self._h1 = 1
        elif tag == "meta":
            values = dict(attrs)
            name = (values.get("property") or values.get("name") or "").lower()
            if name in _TITLE_META and values.get("content"):
                self.titles.append(values["content"] or "")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED_TAGS:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag == "h1" and self._h1 == 1:
            self._h1 = 2

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title.append(data)
        elif not self._skip:
            self.body.append(data)
            if self._h1 == 1:
                self.titles.append(data)


def _html_page(text: str) -> dict[str, Any]:
    parser = _Text()
    parser.feed(text)
    parser.close()
    title = " ".join(" ".join(parser.title).split()).casefold()
    if any(bot in title.replace("\u2019", "'") for bot in _BOT_TITLES):
        return {"kind": "failed", "reason": "bot check"}
    return _words(" ".join([*parser.title, *parser.titles]), " ".join(parser.body))


def _pdf_page(content: bytes) -> dict[str, Any]:
    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            text = " ".join(doc[i].get_text() for i in range(min(_PDF_PAGES, doc.page_count)))
    except (RuntimeError, ValueError):
        return {"kind": "failed", "reason": "unreadable PDF"}
    return _words("", text)


def _words(head: str, body: str) -> dict[str, Any]:
    """The words compared with the cited title: the page's titles and the
    opening ``_LEAD_WORDS`` words of its text."""
    body_tokens = title_tokens(body, from_pdf=True)
    return {
        "kind": "page",
        "head": title_tokens(head),
        "lead": body_tokens[:_LEAD_WORDS],
        "body_words": len(body_tokens),
    }


def _hugging_face_repo(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").casefold().removeprefix("www.")
    return host == "huggingface.co" and bool(_HF_REPO_RE.match(parts.path))


def _search_page(parts: SplitResult) -> bool:
    """A search engine's or a site's search: it shows whatever it was asked."""
    host = (parts.hostname or "").casefold()
    path = unquote(parts.path).casefold()
    if _SEARCH_HOST_RE.match(host) or "special:search" in path:
        return True
    if host.removeprefix("www.") == "github.com" and path.rstrip("/") == "/search":
        return True
    params = {k.casefold() for k, _ in parse_qsl(parts.query, keep_blank_values=True)}
    return bool(params & _SEARCH_PARAMS)


def _connect_failure(exc: BaseException) -> str | None:
    """'no such host' or 'connection refused' when ``exc`` was caused by one."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, socket.gaierror) and cur.errno in _NO_HOST:
            return "no such host"
        if isinstance(cur, ConnectionRefusedError) or (
            isinstance(cur, OSError) and cur.errno == errno.ECONNREFUSED
        ):
            return "connection refused"
        cur = cur.__cause__ or cur.__context__
    return None


@dataclass(frozen=True)
class _Got:
    url: str
    status: int
    content_type: str
    body: bytes = b""
    charset: str = "utf-8"
    location: str = ""
    truncated: bool = False

    @property
    def text(self) -> str:
        try:
            return self.body.decode(self.charset, errors="replace")
        except LookupError:
            return self.body.decode("utf-8", errors="replace")


def _got(url: str, response: httpx.Response, body: bytes = b"", truncated: bool = False) -> _Got:
    kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
    return _Got(
        url,
        response.status_code,
        kind,
        body,
        response.charset_encoding or "utf-8",
        response.headers.get("location", ""),
        truncated,
    )


def _readable(content_type: str) -> bool:
    return not content_type or content_type == "application/pdf" or content_type.startswith(_TEXT_TYPES)


def _lasting(page: dict[str, Any]) -> bool:
    """Whether a fetch result is worth caching: a page, or an HTTP answer
    that the page is gone. A missing host or refused connection may be a
    passing outage."""
    return page.get("kind") == "page" or (
        page.get("kind") == "dead" and page.get("reason") in _DEAD_REASONS
    )


def _resolve(host: str) -> list[str]:
    """The addresses ``host`` resolves to."""
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]


def _local(address: str) -> bool:
    """Whether ``address`` is not a public one (loopback, private, shared,
    link-local, reserved, unspecified) or is multicast: a cited link must
    not reach the user's own machine or network."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global or ip.is_multicast


class _PinnedTransport(httpx.BaseTransport):
    """Connect to the address the host was checked at, not to whatever a
    second DNS lookup answers: the Host header and TLS server name stay the
    host's, so the certificate is still checked against it."""

    def __init__(self, inner: httpx.BaseTransport | None = None) -> None:
        self._inner = inner or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        address = request.extensions.get(_ADDRESS)
        if address:
            request.extensions = {**request.extensions, "sni_hostname": request.url.host}
            request.url = request.url.copy_with(host=address)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


class LinkChecker:
    """Fetch cited links: cached, throttled per host, one fetch per URL a run.

    Only http and https links on the default ports are opened, and only to
    hosts that resolve to public addresses, and the connection goes to the
    address checked; redirects are followed by hand
    (at most ``_MAX_REDIRECTS``) so each hop is checked, throttled and listed
    in ``sent``. A fetch stops after ``_DEADLINE_S`` seconds in all: each
    request gets only the time left, and none starts once it is spent.
    """

    def __init__(
        self,
        *,
        cache: ResponseCache | None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        min_interval_s: float = _MIN_INTERVAL_S,
        resolve: Callable[[str], list[str]] = _resolve,
    ) -> None:
        self._cache = cache
        self._client = client or httpx.Client(timeout=_TIMEOUT_S, transport=_PinnedTransport())
        self._sleep = sleep
        self._clock = clock
        self._min_interval_s = min_interval_s
        self._resolve = resolve
        self._lock = threading.Lock()
        self._last: dict[str, float] = {}
        self._pages: dict[str, dict[str, Any]] = {}
        self._requests = 0
        self._sent: list[SentQuery] = []

    @property
    def requests(self) -> int:
        return self._requests

    @property
    def sent(self) -> list[SentQuery]:
        return list(self._sent)

    def check(self, url: str, title: str) -> LinkCheck:
        """Whether ``url`` is dead, shows a page whose titles and opening text
        hold at least 80% of the content words of ``title`` (plural forms
        folded), shows another page, or could not be checked.

        A page holding at most one title word, or under 30% of them, is
        unrelated; one in between could not be checked. Words in the link's
        query count neither way, and search pages are not opened.
        """
        try:
            parts = urlsplit(url)
            httpx.URL(url)  # IDNA-encodes the host: the codec raises UnicodeError
        except (ValueError, httpx.InvalidURL):
            return LinkCheck("unchecked", "invalid link")
        if _search_page(parts):
            return LinkCheck("unchecked", "a search page")
        page, sent = self._page(url)
        if page["kind"] == "dead":
            return LinkCheck("dead", page["reason"], sent)
        if page["kind"] in ("failed", "refused"):
            return LinkCheck("unchecked", page["reason"], sent)
        cited = [t for t in title_tokens(title, from_pdf=True) if t not in STOPWORDS]
        if not cited:
            return LinkCheck("unchecked", "the cited title has no words to look for", sent)
        in_query = set(title_tokens(unquote_plus(parts.query)))
        wanted = list(dict.fromkeys(cited))
        if any(word_forms(w) & in_query for w in wanted):
            return LinkCheck("unchecked", "the link's query holds title words", sent)
        if len(wanted) == 1:
            # Any long page may hold one word: only its title or heading counts.
            if word_forms(wanted[0]) & set(page["head"]):
                return LinkCheck("mentions_title", "", sent)
            return LinkCheck("unchecked", "the one-word title is not the page's title", sent)
        tokens: list[str] = page["head"] + page["lead"]
        # A cited word may be split on the page ("Deep Scaler" for "Deepscaler").
        words = {*tokens, *(a + b for a, b in pairwise(tokens))}
        found = sum(1 for w in wanted if word_forms(w) & words)
        if 5 * found >= 4 * len(wanted):
            return LinkCheck("mentions_title", "", sent)
        if page["body_words"] < _MIN_BODY_WORDS:
            return LinkCheck("unchecked", "the page has no text without JavaScript", sent)
        verdict: LinkVerdict = (
            "unrelated" if found <= 1 or 10 * found < 3 * len(wanted) else "unchecked"
        )
        return LinkCheck(verdict, f"it mentions {found} of {len(wanted)} title words", sent)

    def _page(self, url: str) -> tuple[dict[str, Any], list[SentQuery]]:
        if url in self._pages:
            return self._pages[url], []
        key = {"source": "web", "url": url, "format": 2}
        if self._cache is not None:
            try:
                hit = self._cache.get(key)
                if isinstance(hit, dict) and hit.get("kind") == "dead":
                    hit = self._cache.get(key, ttl_days=_DEAD_TTL_DAYS)
            except OSError:
                hit = None
            if isinstance(hit, dict) and _lasting(hit):
                self._pages[url] = hit
                return hit, []
        sent: list[SentQuery] = []
        page = self._fetch(url, sent)
        self._pages[url] = page
        if self._cache is not None and _lasting(page):
            try:
                self._cache.put(key, page)
            except OSError:
                pass
        return page, sent

    def _throttle(self, host: str) -> None:
        """Wait for this request's turn at ``host``. Each request books the
        next free slot under the lock, so threads reaching one host (a
        redirect target shared by several links) go one second apart, in
        the order they booked."""
        with self._lock:
            now = self._clock()
            last = self._last.get(host)
            slot = now if last is None else max(now, last + self._min_interval_s)
            self._last[host] = slot
            self._requests += 1
        if slot > now:
            self._sleep(slot - now)

    def _refused(self, url: str) -> dict[str, Any] | str:
        """Why ``url`` must not be requested, as a page dict, or the public
        address to connect to."""
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError:
            return {"kind": "refused", "reason": "invalid link"}
        if parts.scheme.casefold() not in ("http", "https"):
            return {"kind": "refused", "reason": "only http and https links are opened"}
        if port not in (None, 80, 443):
            return {"kind": "refused", "reason": "it names a port other than 80 or 443"}
        if not parts.hostname:
            return {"kind": "refused", "reason": "invalid link"}
        try:
            addresses = self._resolve(parts.hostname)
        except socket.gaierror as exc:
            if exc.errno in _NO_HOST:
                # A host of one label is a link misread from the PDF.
                if "." not in parts.hostname:
                    return {"kind": "refused", "reason": "invalid link"}
                return {"kind": "dead", "reason": "no such host"}
            return {"kind": "failed", "reason": "network error"}
        except (OSError, ValueError):  # UnicodeError from the IDNA codec
            return {"kind": "refused", "reason": "invalid link"}
        if not addresses or any(_local(a) for a in addresses):
            return {"kind": "refused", "reason": "it points to a local or private address"}
        return addresses[0].split("%", 1)[0]

    def _send(
        self, method: str, url: str, deadline: float, sent: list[SentQuery], limit: int = _MAX_BYTES
    ) -> _Got | dict[str, Any]:
        """``method`` on ``url``, following redirects hop by hop; what came
        back, or the page dict for a refused or failed request."""
        for _ in range(_MAX_REDIRECTS + 1):
            address = self._refused(url)
            if isinstance(address, dict):
                return address
            query = SentQuery(source="web", kind="url", query=url)
            if query not in sent:
                sent.append(query)
                with self._lock:
                    self._sent.append(query)
            got = self._request(method, url, address, deadline, limit)
            if isinstance(got, dict) or got.status not in _REDIRECT_STATUS or not got.location:
                return got
            try:
                url = str(httpx.URL(url).join(got.location))
            except (httpx.InvalidURL, ValueError):
                return {"kind": "refused", "reason": "invalid link"}
        return {"kind": "failed", "reason": "too many redirects"}

    def _request(
        self, method: str, url: str, address: str, deadline: float, limit: int
    ) -> _Got | dict[str, Any]:
        """What came back, or the page dict for a failed request; a body
        is read up to ``limit`` bytes, asked for with a Range header when
        below ``_MAX_BYTES``."""
        self._throttle(urlsplit(url).hostname or "")
        remaining = deadline - self._clock()
        if remaining <= 0:
            return {"kind": "failed", "reason": "timeout"}
        timeout = httpx.Timeout(remaining)
        pin = {_ADDRESS: address}
        # Sites a reference cites see no contact address, unlike the sources.
        headers = {"User-Agent": user_agent(contact=False)}
        if method == "GET" and limit < _MAX_BYTES:
            headers["Range"] = f"bytes=0-{limit - 1}"
        try:
            if method == "HEAD":
                return _got(url, self._client.request(
                    "HEAD", url, headers=headers, follow_redirects=False, timeout=timeout, extensions=pin
                ))
            with self._client.stream(
                "GET", url, headers=headers, follow_redirects=False, timeout=timeout, extensions=pin
            ) as response:
                if response.status_code in _REDIRECT_STATUS:
                    return _got(url, response)
                body = bytearray()
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) >= limit:
                        return _got(url, response, bytes(body[:limit]), truncated=True)
                    if self._clock() > deadline:
                        return {"kind": "failed", "reason": "timeout"}
                return _got(url, response, bytes(body))
        except httpx.TimeoutException:
            return {"kind": "failed", "reason": "timeout"}
        except httpx.TransportError as exc:
            if reason := _connect_failure(exc):
                return {"kind": "dead", "reason": reason}
            return {"kind": "failed", "reason": "network error"}
        except (httpx.InvalidURL, ValueError):  # UnicodeError from the IDNA codec
            return {"kind": "failed", "reason": "invalid link"}
        except httpx.HTTPError as exc:
            return {"kind": "failed", "reason": type(exc).__name__}

    def _fetch(self, url: str, sent: list[SentQuery]) -> dict[str, Any]:
        deadline = self._clock() + _DEADLINE_S
        head = self._send("HEAD", url, deadline, sent)
        # Out of time, or a redirect loop the GET would follow as well.
        if isinstance(head, dict) and (head["kind"] in ("dead", "refused") or head in _FINAL_FAILURES):
            return head
        if isinstance(head, _Got) and head.status < 400 and not _readable(head.content_type):
            return {"kind": "failed", "reason": f"it serves {head.content_type}"}
        # Some servers refuse or mishandle HEAD: the GET decides.
        pdf = isinstance(head, _Got) and head.status < 400 and head.content_type == "application/pdf"
        got = self._send("GET", url, deadline, sent, _PDF_BYTES if pdf else _MAX_BYTES)
        if isinstance(got, dict):
            return got
        if got.status in _DEAD_STATUS:
            return {"kind": "dead", "reason": f"HTTP {got.status}"}
        if got.status == 401 and _hugging_face_repo(got.url):
            return {"kind": "dead", "reason": "HTTP 401: no such Hugging Face repository"}
        if got.status >= 400 or got.status in (202, 416) or got.status in _REDIRECT_STATUS:
            return {"kind": "failed", "reason": f"HTTP {got.status}"}
        kind = got.content_type
        if kind == "application/pdf":
            # Only the first pages of a long PDF are read, when its opening
            # bytes can be parsed on their own.
            page = _pdf_page(got.body)
            readable = page["kind"] == "page" and (page["body_words"] > 0 or not got.truncated)
            return page if readable else _TOO_LARGE
        if not _readable(kind):
            return {"kind": "failed", "reason": f"it serves {kind}"}
        if got.truncated:
            # The title may be anywhere in a page cut short: never unrelated.
            return _TOO_LARGE
        if not kind or "html" in kind or "xml" in kind:
            return _html_page(got.text)
        return _words("", got.text)
