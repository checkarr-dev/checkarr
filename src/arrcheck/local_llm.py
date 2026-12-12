"""Client for an author-run OpenAI-style LLM server (Ollama, LM Studio, llama.cpp).

The server must be on this machine or the private network; only
``GET {base}/models`` and ``POST {base}/chat/completions`` are used.
"""

from __future__ import annotations

import contextlib
import ipaddress
import re
import socket
from collections.abc import Callable
from typing import Any

import httpx

from arrcheck.json_reply import parse_json_response
from arrcheck.refs.cache import ResponseCache, default_cache_dir
from arrcheck.schemas import StrictModel


# Reasoning models (Qwen3, DeepSeek-R1) may put their thinking before the answer.
_THINK = re.compile(r"\A\s*<think>.*?</think>", re.DOTALL)

# Answers to a request whose fields the server does not accept.
_REFUSED = (400, 422)


class LLMRun(StrictModel):
    model: str
    base_url: str
    calls: int
    failed: int


def _resolve(host: str) -> list[str]:
    return list(dict.fromkeys(str(info[4][0]) for info in socket.getaddrinfo(host, None)))


# Loopback, private (RFC 1918, IPv6 unique local) and link-local networks.
_LOCAL_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
        "::1/128", "fc00::/7", "fe80::/10",
    )
)


def _is_local(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in _LOCAL_NETWORKS)


def _parse(base_url: str) -> httpx.URL:
    try:
        url = httpx.URL(base_url)
        port = url.port
    except (httpx.InvalidURL, ValueError) as exc:
        raise ValueError(f"invalid LLM server URL {base_url}: {exc}") from exc
    if url.scheme not in ("http", "https"):
        raise ValueError(f"LLM server URL must start with http:// or https://: {base_url}")
    if not url.host:
        raise ValueError(f"LLM server URL has no host: {base_url}")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError(f"LLM server URL has an invalid port: {base_url}")
    if url.userinfo or "?" in base_url or "#" in base_url:
        raise ValueError(
            f"LLM server URL must not contain a user name, query or fragment: {base_url}"
        )
    # The endpoint paths are built from the decoded path, which must not turn
    # into a query, a fragment or a control character.
    if any(c in "?#" or ord(c) < 32 or ord(c) == 127 for c in url.path):
        raise ValueError(f"LLM server URL has an encoded ?, # or control character: {base_url}")
    return url


def check_endpoint(
    base_url: str, resolve: Callable[[str], list[str]] = _resolve
) -> list[str]:
    """Return the addresses to connect to, in order; raise ValueError unless
    the URL is a plain http(s) URL and every address of the host is loopback,
    private or link-local."""
    host = _parse(base_url).host
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
        addrs = [host]
    except ValueError:
        try:
            addrs = resolve(host)
        except OSError as exc:
            raise ValueError(f"cannot resolve LLM server host {host}: {exc}") from exc
    if not addrs:
        raise ValueError(f"cannot resolve LLM server host {host}")
    for addr in addrs:
        if not _is_local(addr):
            raise ValueError(
                f"LLM server must be on this machine or the private network: {host} is {addr}"
            )
    return addrs


class _PinnedTransport(httpx.BaseTransport):
    """Connect only to the addresses the host was checked at, so a later DNS
    answer cannot send the paper elsewhere; the Host header and TLS server
    name stay the host's. An address that refuses the connection is skipped
    for the next one (``localhost`` may resolve to ::1 for a server that
    listens on 127.0.0.1 only), and the one that answered is tried first
    from then on."""

    def __init__(self, addresses: list[str], inner: httpx.BaseTransport) -> None:
        self._addresses = list(addresses)
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        url, extensions = request.url, request.extensions
        for index, address in enumerate(self._addresses):
            if url.host != address:
                request.extensions = {**extensions, "sni_hostname": url.host}
                request.url = url.copy_with(host=address)
            try:
                response = self._inner.handle_request(request)
            except httpx.ConnectError:
                if index == len(self._addresses) - 1:
                    raise
                continue
            if index:
                self._addresses.insert(0, self._addresses.pop(index))
            return response
        raise AssertionError("no address to connect to")

    def close(self) -> None:
        self._inner.close()


class LocalLLM:
    def __init__(
        self,
        base_url: str,
        model: str | None,
        *,
        cache: ResponseCache | None = None,
        timeout_s: float = 300.0,
        transport: httpx.BaseTransport | None = None,
        resolve: Callable[[str], list[str]] = _resolve,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        addresses = check_endpoint(self.base_url, resolve)
        url = _parse(self.base_url)
        self._models_url = url.copy_with(path=url.path.rstrip("/") + "/models")
        self._chat_url = url.copy_with(path=url.path.rstrip("/") + "/chat/completions")
        self.model: str = model or ""
        self.calls = 0
        self.failed = 0
        # Optional request fields: JSON mode, and no hidden thinking so that a
        # reasoning model (Qwen3 in Ollama) does not spend max_tokens before
        # the reply. Cleared after a server rejects them (LM Studio rejects
        # response_format).
        self._extras: dict[str, Any] = {
            "response_format": {"type": "json_object"},
            "reasoning_effort": "none",
        }
        self._cache = cache if cache is not None else ResponseCache(default_cache_dir() / "llm")
        pinned = _PinnedTransport(addresses, transport or httpx.HTTPTransport())
        self._client = httpx.Client(
            timeout=timeout_s, transport=pinned, trust_env=False, follow_redirects=False
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LocalLLM:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def preflight(self) -> str:
        """Check the server answers and pick the model; return the model used."""
        try:
            resp = self._client.get(self._models_url)
            resp.raise_for_status()
            models = [str(m["id"]) for m in resp.json()["data"]]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"cannot reach LLM server at {self.base_url}: {exc}") from exc
        listed = ", ".join(models) or "none"
        if self.model:
            if self.model not in models:
                raise ValueError(
                    f"model {self.model} is not served at {self.base_url}; available: {listed}"
                )
        elif len(models) == 1:
            self.model = models[0]
        else:
            raise ValueError(f"choose a model with --llm-model; available: {listed}")
        return self.model

    def chat_json(
        self,
        system: str,
        user: str,
        max_tokens: int = 1024,
        require: Callable[[dict], bool] | None = None,
    ) -> dict | None:
        """Return the reply parsed as a JSON object, or None on any failure.

        A reply ``require`` rejects counts as failed and is not cached.
        """
        key = {
            "base_url": self.base_url,
            "model": self.model,
            "system": system,
            "user": user,
            "max_tokens": max_tokens,
        }
        cached = self._cache.get(key)
        if isinstance(cached, dict) and (require is None or require(cached)):
            return cached
        self.calls += 1
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        value: Any = None
        try:
            resp = self._post(body)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("reply content is not text")
            value, _ = parse_json_response(_THINK.sub("", content, count=1))
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            value = None
        if not isinstance(value, dict) or (require is not None and not require(value)):
            self.failed += 1
            return None
        with contextlib.suppress(OSError):
            self._cache.put(key, value)
        return value

    def _post(self, body: dict) -> httpx.Response:
        """POST a chat request with the optional fields the server accepts.

        If the server refuses the request (HTTP 400 or 422), it is sent again
        with fewer optional fields, one subset at a time: each field alone in
        order, then none. The first subset accepted is kept for later calls.
        Any other error ends the probe and leaves the fields as they were,
        as does a refusal of every subset, since the refusal may be about
        something else (such as a prompt too long for the model).
        """
        resp = self._client.post(self._chat_url, json={**body, **self._extras})
        if resp.status_code not in _REFUSED or not self._extras:
            return resp
        names = list(self._extras)
        subsets = [[name] for name in names] if len(names) > 1 else []
        for subset in [*subsets, []]:
            extras = {name: self._extras[name] for name in subset}
            resp = self._client.post(self._chat_url, json={**body, **extras})
            if resp.is_success:
                self._extras = extras
            if resp.status_code not in _REFUSED:
                return resp
        return resp

    def run_info(self) -> LLMRun:
        return LLMRun(
            model=self.model, base_url=self.base_url, calls=self.calls, failed=self.failed
        )
