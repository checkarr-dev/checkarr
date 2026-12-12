"""Source protocol and a cached, rate-limited HTTP base class."""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any, ClassVar, Literal, Protocol

import httpx

from arrcheck import __version__
from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.model import SentQuery, SourceName, SourceRecord

SourceErrorKind = Literal[
    "network", "timeout", "http", "rate_limited", "blocked", "bad_response"
]

_MAX_RETRIES = 3
_RETRY_STATUS = frozenset({408, 429})
_TIMEOUT_S = 30.0
_MAX_RETRY_AFTER_S = 60
# Title of the bot-check page DBLP (and its mirrors) serve instead of results.
_BOT_CHECK = "making sure you're not a bot"


class SourceError(Exception):
    """A source could not answer a query."""

    def __init__(self, kind: SourceErrorKind, message: str = "") -> None:
        super().__init__(message or kind)
        self.kind: SourceErrorKind = kind


class Source(Protocol):
    name: SourceName

    def by_ids(
        self, dois: list[str], arxiv_ids: list[str]
    ) -> dict[str, SourceRecord | None]: ...

    def by_title(
        self, title: str, surname: str | None = None
    ) -> list[SourceRecord]: ...

    @property
    def requests(self) -> int: ...

    @property
    def sent(self) -> list[SentQuery]: ...


def user_agent(*, contact: bool = True) -> str:
    """The User-Agent; with ``contact``, the CHECKARR_MAILTO address."""
    mailto = os.environ.get("CHECKARR_MAILTO") if contact else None
    if mailto:
        return f"checkarr/{__version__} (+mailto:{mailto})"
    return f"checkarr/{__version__}"


Parse = Callable[[Any], Any]
# Raised by parsers indexing into a body of an unexpected shape.
_SHAPE_ERRORS = (KeyError, IndexError, TypeError, ValueError, AttributeError)


def _decode(url: str, response: httpx.Response, fmt: Literal["json", "text"]) -> Any:
    """The response body as JSON or text; a bot check or other HTML page raises."""
    status = response.status_code
    html = "text/html" in response.headers.get("content-type", "")
    if status == 202 or (
        html and _BOT_CHECK in response.text.casefold().replace("&#39;", "'")
    ):
        raise SourceError("blocked", f"{url}: HTTP {status} bot-check page (blocked)")
    if html:
        what = "non-JSON" if fmt == "json" else "HTML"
        raise SourceError(
            "rate_limited",
            f"{url}: HTTP {status} {what} response (blocked or challenge page)",
        )
    if fmt == "text":
        return response.text
    try:
        return response.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SourceError("bad_response", f"{url}: invalid JSON") from exc


def _parsed(url: str, parse: Parse | None, value: Any) -> Any:
    if parse is None:
        return value
    try:
        return parse(value)
    except SourceError:
        raise
    except _SHAPE_ERRORS as exc:
        raise SourceError(
            "bad_response", f"{url}: unexpected response ({type(exc).__name__}: {exc})"
        ) from exc


def _retry_after(response: httpx.Response) -> int:
    """Retry-After in whole seconds; HTTP-date or malformed values count as 0."""
    value = response.headers.get("Retry-After", "").strip()
    return int(value) if value.isdecimal() else 0


class HttpSource:
    """Base for HTTP sources: cache, per-instance throttle, retries."""

    name: ClassVar[SourceName]

    def __init__(
        self,
        *,
        cache: ResponseCache | None,
        min_interval_s: float,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        headers: Mapping[str, str] | None = None,
        extra_params: Mapping[str, str] | None = None,
    ) -> None:
        # Extra request headers (e.g. an API key) and query parameters (e.g. a
        # contact mailto); never part of the cache key or `sent`.
        self._headers = dict(headers or {})
        self._extra_params = dict(extra_params or {})
        self._cache = cache
        self._min_interval_s = min_interval_s
        self._client = client or httpx.Client(timeout=_TIMEOUT_S, follow_redirects=True)
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None
        self._requests = 0
        self._sent: list[SentQuery] = []
        self._offline: SourceError | None = None

    @property
    def requests(self) -> int:
        return self._requests

    @property
    def sent(self) -> list[SentQuery]:
        return list(self._sent)

    @contextlib.contextmanager
    def cache_only(self, error: SourceError) -> Iterator[None]:
        """Answer only from the cache; a miss raises ``error`` without a request.
        Nested uses restore the outer mode on exit."""
        previous = self._offline
        self._offline = error
        try:
            yield
        finally:
            self._offline = previous

    def _get_json(
        self,
        url: str,
        params: dict[str, Any],
        *,
        sent: SentQuery,
        parse: Parse | None = None,
    ) -> Any:
        return self._call("GET", url, params, None, "json", sent, parse)

    def _get_text(
        self,
        url: str,
        params: dict[str, Any],
        *,
        sent: SentQuery | list[SentQuery],
        parse: Parse | None = None,
    ) -> Any:
        return self._call("GET", url, params, None, "text", sent, parse)

    def _post_json(
        self,
        url: str,
        params: dict[str, Any],
        body: Any,
        *,
        sent: SentQuery | list[SentQuery],
        parse: Parse | None = None,
    ) -> Any:
        return self._call("POST", url, params, body, "json", sent, parse)

    def _call(
        self,
        method: str,
        url: str,
        params: dict[str, Any],
        body: Any,
        fmt: Literal["json", "text"],
        sent: SentQuery | list[SentQuery],
        parse: Parse | None,
    ) -> Any:
        """Answer from the cache or the network, as ``parse`` of the decoded body.

        ``parse`` gets the decoded body (None for a 404) and raises SourceError
        (or a lookup/type/value error) for a body it does not accept. Only
        accepted bodies are cached; a cached body ``parse`` rejects is a miss.
        ``sent`` is recorded only when a request goes out, not for a cache hit.
        """
        queries = sent if isinstance(sent, list) else [sent]
        key = {
            "source": self.name,
            "method": method,
            "format": fmt,
            "url": url,
            "params": params,
            "body": body,
        }
        if self._cache is not None:
            try:
                hit = self._cache.get(key)
            except OSError:
                hit = None
            if isinstance(hit, dict) and "value" in hit:
                with contextlib.suppress(SourceError):  # a rejected entry is a miss
                    return _parsed(url, parse, hit["value"])
        if self._offline is not None:
            raise self._offline
        self._sent.extend(queries)
        response = self._send(method, url, params, body)
        value = None if response is None else _decode(url, response, fmt)
        result = _parsed(url, parse, value)
        if self._cache is not None:
            # Best-effort; wrapped so a cached 404 (None) is distinguishable from a miss.
            with contextlib.suppress(OSError):
                self._cache.put(key, {"value": value})
        return result

    def _throttle(self) -> None:
        if self._last_request is not None:
            wait = self._min_interval_s - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def _send(
        self, method: str, url: str, params: dict[str, Any], body: Any
    ) -> httpx.Response | None:
        """Return the response, None for 404, or raise SourceError."""
        headers = {**self._headers, "User-Agent": user_agent()}
        params = {**params, **self._extra_params}
        for attempt in range(_MAX_RETRIES + 1):
            self._throttle()
            self._requests += 1
            delay = float(2**attempt)
            try:
                response = self._client.request(
                    method, url, params=params, json=body, headers=headers
                )
            except httpx.TimeoutException as exc:
                error = SourceError("timeout", f"{url}: {exc}")
            except httpx.TransportError as exc:
                error = SourceError("network", f"{url}: {exc}")
            except httpx.RequestError as exc:
                # Redirect loops, undecodable bodies: retrying does not help.
                raise SourceError("bad_response", f"{url}: {exc}") from exc
            else:
                status = response.status_code
                if status == 404:
                    return None
                if status < 400:
                    return response
                if status not in _RETRY_STATUS and status < 500:
                    raise SourceError("http", f"{url}: HTTP {status}")
                kind: SourceErrorKind = "rate_limited" if status == 429 else "http"
                error = SourceError(kind, f"{url}: HTTP {status}")
                retry_after = _retry_after(response)
                if retry_after > _MAX_RETRY_AFTER_S:
                    raise SourceError(
                        "rate_limited", f"{url}: Retry-After {retry_after}s"
                    )
                delay = max(delay, float(retry_after))
            if attempt == _MAX_RETRIES:
                raise error
            self._sleep(delay)
        raise AssertionError("unreachable")
