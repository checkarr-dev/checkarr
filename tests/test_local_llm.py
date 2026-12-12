"""Tests for the local OpenAI-style LLM client."""

from __future__ import annotations

import json

import httpx
import pytest

from arrcheck.local_llm import LocalLLM, check_endpoint
from arrcheck.refs.cache import ResponseCache

BASE = "http://localhost:11434/v1"


def _transport(models, content="{}", hits=None, error=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if hits is not None:
            hits.append(request)
        if error is not None:
            raise error
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in models]})
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _llm(tmp_path, transport, model="qwen3:8b"):
    return LocalLLM(BASE, model, cache=ResponseCache(tmp_path), transport=transport)


def test_check_endpoint_accepts_local_and_private():
    for url in (
        "http://localhost:11434/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:1234/v1",
        "http://192.168.1.5:11434/v1",
        "http://10.0.0.2/v1",
    ):
        check_endpoint(url)
    check_endpoint("http://gpu-box.local/v1", resolve=lambda h: ["192.168.1.9"])


def test_check_endpoint_refuses_public():
    match = "this machine or the private network"
    with pytest.raises(ValueError, match=match):
        check_endpoint("http://8.8.8.8:11434/v1")
    with pytest.raises(ValueError, match=match):
        check_endpoint("https://api.openai.com/v1", resolve=lambda h: ["104.18.6.192"])
    with pytest.raises(ValueError, match=match):
        check_endpoint("http://mixed.lan/v1", resolve=lambda h: ["192.168.1.9", "104.18.6.192"])


def test_preflight_picks_only_model(tmp_path):
    llm = _llm(tmp_path, _transport(["qwen3:8b"]), model=None)
    assert llm.preflight() == "qwen3:8b"
    assert llm.model == "qwen3:8b"


def test_preflight_many_models_needs_choice(tmp_path):
    llm = _llm(tmp_path, _transport(["qwen3:8b", "llama3:8b"]), model=None)
    with pytest.raises(ValueError) as exc:
        llm.preflight()
    assert "qwen3:8b" in str(exc.value) and "llama3:8b" in str(exc.value)


def test_preflight_unknown_model(tmp_path):
    llm = _llm(tmp_path, _transport(["qwen3:8b"]), model="gemma:2b")
    with pytest.raises(ValueError, match="gemma:2b"):
        llm.preflight()


def test_preflight_unreachable(tmp_path):
    llm = _llm(tmp_path, _transport([], error=httpx.ConnectError("refused")))
    with pytest.raises(ValueError, match="localhost:11434/v1"):
        llm.preflight()


def test_chat_json_returns_object(tmp_path):
    hits: list[httpx.Request] = []
    llm = _llm(tmp_path, _transport(["qwen3:8b"], content='{"a": 1}', hits=hits))
    assert llm.chat_json("sys", "user") == {"a": 1}
    body = json.loads(hits[-1].content)
    assert body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert body["reasoning_effort"] == "none"  # reasoning models would think the reply away
    assert body["model"] == "qwen3:8b"
    assert (llm.calls, llm.failed) == (1, 0)


def test_chat_json_bad_json_is_failure(tmp_path):
    llm = _llm(tmp_path, _transport(["qwen3:8b"], content="Sure! here"))
    assert llm.chat_json("sys", "user") is None
    assert (llm.calls, llm.failed) == (1, 1)


def test_chat_json_non_object_is_failure(tmp_path):
    llm = _llm(tmp_path, _transport(["qwen3:8b"], content="[1, 2]"))
    assert llm.chat_json("sys", "user") is None
    assert llm.failed == 1


def test_chat_json_http_error_is_failure(tmp_path):
    llm = _llm(tmp_path, _transport([], error=httpx.ReadTimeout("slow")))
    assert llm.chat_json("sys", "user") is None
    assert (llm.calls, llm.failed) == (1, 1)


def test_chat_json_cached(tmp_path):
    hits: list[httpx.Request] = []
    llm = _llm(tmp_path, _transport(["qwen3:8b"], content='{"a": 1}', hits=hits))
    assert llm.chat_json("sys", "user") == {"a": 1}
    assert llm.chat_json("sys", "user") == {"a": 1}
    assert len(hits) == 1
    assert llm.calls == 1
    run = llm.run_info()
    assert (run.model, run.base_url, run.calls, run.failed) == ("qwen3:8b", BASE, 1, 0)


def test_chat_json_null_content_is_failure(tmp_path):
    llm = _llm(tmp_path, _transport(["qwen3:8b"], content=None))
    assert llm.chat_json("sys", "user") is None
    assert (llm.calls, llm.failed) == (1, 1)


def test_client_ignores_proxy_env(tmp_path, monkeypatch):
    # httpx skips env proxies whenever a transport is supplied, so check the
    # setting that governs the real (transport-less) client.
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(var, "http://proxy.example.com:3128")
    llm = LocalLLM(BASE, "qwen3:8b", cache=ResponseCache(tmp_path))
    assert llm._client.trust_env is False


def test_check_endpoint_unwraps_ipv4_mapped():
    with pytest.raises(ValueError, match="this machine or the private network"):
        check_endpoint("http://[::ffff:8.8.8.8]/v1")
    check_endpoint("http://[::ffff:127.0.0.1]/v1")


def test_chat_json_wrong_shape_is_failure_and_not_cached(tmp_path):
    hits: list[httpx.Request] = []
    llm = _llm(tmp_path, _transport(["qwen3:8b"], content='{"a": 1}', hits=hits))

    def has_answers(reply: dict) -> bool:
        return isinstance(reply.get("answers"), list)

    assert llm.chat_json("sys", "user", require=has_answers) is None
    assert llm.chat_json("sys", "user", require=has_answers) is None
    assert len(hits) == 2
    assert (llm.calls, llm.failed) == (2, 2)


def test_chat_json_strips_think_block(tmp_path):
    content = '<think>\nThe user wants {"a": 2}? No.\n</think>\n\n{"a": 1}'
    llm = _llm(tmp_path, _transport(["qwen3:8b"], content=content))
    assert llm.chat_json("sys", "user") == {"a": 1}
    assert (llm.calls, llm.failed) == (1, 0)


def test_invalid_url_rejected():
    for url in ("http://localhost:abc/v1", "http://[::1/v1"):
        with pytest.raises(ValueError, match="LLM server URL"):
            LocalLLM(url, "qwen3:8b")


@pytest.mark.parametrize(
    "url",
    [
        "http://[2002:808:808::1]/v1",  # 6to4 relays to a public IPv4 host
        "http://[2001::1]/v1",  # Teredo
        "http://[64:ff9b:1::808:808]/v1",  # local-use NAT64
        "http://0.0.0.0/v1",
        "http://[::]/v1",
        "http://240.0.0.1/v1",
        "http://255.255.255.255/v1",
        "http://100.64.0.1/v1",  # carrier-grade NAT, not the user's network
    ],
)
def test_check_endpoint_refuses_non_local_ranges(url):
    with pytest.raises(ValueError, match="this machine or the private network"):
        check_endpoint(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://172.16.0.1/v1",
        "http://169.254.1.2/v1",
        "http://[fd00::1]/v1",
        "http://[fe80::1]/v1",
        "http://127.0.0.2/v1",
    ],
)
def test_check_endpoint_accepts_allowed_ranges(url):
    check_endpoint(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:99999/v1",
        "http://localhost:0/v1",
        "http://localhost/v1#x",
        "http://localhost/v1#",
        "http://localhost/v1?x=1",
        "http://localhost/v1?",
        "ftp://localhost/v1",
        "http://user:pass@localhost/v1",
        "http://user@localhost/v1",
    ],
)
def test_check_endpoint_refuses_malformed(url):
    with pytest.raises(ValueError, match="LLM server URL"):
        check_endpoint(url)


def test_requests_go_to_fixed_paths(tmp_path):
    hits: list[httpx.Request] = []
    llm = LocalLLM(
        "http://localhost:11434/v1/", "qwen3:8b", cache=ResponseCache(tmp_path),
        transport=_transport(["qwen3:8b"], hits=hits),
    )
    llm.preflight()
    llm.chat_json("sys", "user")
    assert [r.url.path for r in hits] == ["/v1/models", "/v1/chat/completions"]
    assert llm.base_url == "http://localhost:11434/v1"


def test_connects_to_the_checked_address(tmp_path):
    answers = iter([["192.168.1.9"], ["8.8.8.8"], ["8.8.8.8"]])
    looked_up: list[str] = []

    def rebinding(host: str) -> list[str]:
        looked_up.append(host)
        return next(answers)

    hits: list[httpx.Request] = []
    llm = LocalLLM(
        "http://gpu-box.lan:11434/v1", "qwen3:8b", cache=ResponseCache(tmp_path),
        transport=_transport(["qwen3:8b"], hits=hits), resolve=rebinding,
    )
    llm.preflight()
    llm.chat_json("sys", "user")
    assert looked_up == ["gpu-box.lan"]
    assert [(r.url.host, r.url.port) for r in hits] == [("192.168.1.9", 11434)] * 2
    assert {r.headers["host"] for r in hits} == {"gpu-box.lan:11434"}


def test_client_does_not_follow_redirects(tmp_path):
    llm = LocalLLM(BASE, "qwen3:8b", cache=ResponseCache(tmp_path))
    assert llm._client.follow_redirects is False
    llm.close()


def test_unwritable_cache_does_not_fail_the_call(tmp_path):
    class ReadOnlyCache(ResponseCache):
        def put(self, key, value):
            raise PermissionError("read-only")

    llm = LocalLLM(BASE, "qwen3:8b", cache=ReadOnlyCache(tmp_path),
                   transport=_transport(["qwen3:8b"], content='{"a": 1}'))
    assert llm.chat_json("sys", "user") == {"a": 1}
    assert (llm.calls, llm.failed) == (1, 0)


def test_context_manager_closes_client(tmp_path):
    with LocalLLM(BASE, "qwen3:8b", cache=ResponseCache(tmp_path),
                  transport=_transport(["qwen3:8b"])) as llm:
        assert llm.preflight() == "qwen3:8b"
    assert llm._client.is_closed


def test_falls_back_to_the_next_checked_address(tmp_path):
    # localhost often resolves to ::1 first while the server listens on 127.0.0.1 only.
    tried: list[str] = []
    served = _transport(["qwen3:8b"], content='{"a": 1}')

    def handler(request: httpx.Request) -> httpx.Response:
        tried.append(request.url.host)
        if request.url.host == "::1":
            raise httpx.ConnectError("refused")
        return served.handle_request(request)

    llm = LocalLLM(
        BASE, "qwen3:8b", cache=ResponseCache(tmp_path), transport=httpx.MockTransport(handler),
        resolve=lambda host: ["::1", "127.0.0.1"],
    )
    assert llm.preflight() == "qwen3:8b"
    assert llm.chat_json("sys", "user") == {"a": 1}
    assert tried[:2] == ["::1", "127.0.0.1"]
    assert set(tried) == {"::1", "127.0.0.1"}


def test_no_fallback_on_other_errors(tmp_path):
    tried: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        tried.append(request.url.host)
        raise httpx.ReadTimeout("slow")

    llm = LocalLLM(
        BASE, "qwen3:8b", cache=ResponseCache(tmp_path), transport=httpx.MockTransport(handler),
        resolve=lambda host: ["::1", "127.0.0.1"],
    )
    with pytest.raises(ValueError, match="cannot reach"):
        llm.preflight()
    assert tried == ["::1"]


def test_every_address_must_be_local_for_fallback():
    with pytest.raises(ValueError, match="this machine or the private network"):
        LocalLLM(BASE, "qwen3:8b", resolve=lambda host: ["::1", "8.8.8.8"])


@pytest.mark.parametrize(
    "url", ["http://localhost:11434/v1%23", "http://localhost:11434/v1%3F", "http://localhost:11434/v1%0A"]
)
def test_encoded_query_fragment_or_control_in_path_refused(url):
    with pytest.raises(ValueError, match="LLM server URL"):
        LocalLLM(url, "qwen3:8b")


EXTRAS = {"response_format", "reasoning_effort"}
RF, RE = frozenset({"response_format"}), frozenset({"reasoning_effort"})


def _rejecting(bodies: list[dict], rejected: set[str], status: int = 400):
    """A server refusing requests that carry any of the ``rejected`` fields."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if rejected & set(body) or "too long" in body["messages"][1]["content"]:
            return httpx.Response(status, json={"error": "bad request"})
        if "flaky" in body["messages"][1]["content"] and len(bodies) > 1:
            return httpx.Response(500)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})

    return httpx.MockTransport(handler)


def _sent(bodies: list[dict]) -> list[frozenset[str]]:
    return [frozenset(EXTRAS & set(b)) for b in bodies]


@pytest.mark.parametrize(
    ("rejected", "status", "probes", "kept"),
    [
        # LM Studio refuses response_format; no thinking is still asked for.
        ({"response_format"}, 400, [RF | RE, RF, RE], RE),
        ({"reasoning_effort"}, 400, [RF | RE, RF], RF),
        (EXTRAS, 400, [RF | RE, RF, RE, frozenset()], frozenset()),
        ({"response_format"}, 422, [RF | RE, RF, RE], RE),  # FastAPI-style validation error
    ],
)
def test_rejected_fields_are_probed_one_at_a_time(tmp_path, rejected, status, probes, kept):
    bodies: list[dict] = []
    llm = _llm(tmp_path, _rejecting(bodies, rejected, status))
    assert llm.chat_json("sys", "user") == {"a": 1}
    assert _sent(bodies) == probes
    assert (llm.calls, llm.failed) == (1, 0)
    assert llm.chat_json("sys", "other") == {"a": 1}
    assert _sent(bodies[len(probes):]) == [kept]
    assert (llm.calls, llm.failed) == (2, 0)


def test_bad_request_for_every_subset_keeps_the_fields(tmp_path):
    # A prompt too long for the server is refused whatever fields it carries.
    bodies: list[dict] = []
    llm = _llm(tmp_path, _rejecting(bodies, set()))
    assert llm.chat_json("sys", "too long") is None
    assert _sent(bodies) == [RF | RE, RF, RE, frozenset()]
    assert (llm.calls, llm.failed) == (1, 1)
    assert llm.chat_json("sys", "short") == {"a": 1}
    assert _sent(bodies[4:]) == [RF | RE]


def test_server_error_while_probing_stops_and_keeps_the_fields(tmp_path):
    bodies: list[dict] = []
    llm = _llm(tmp_path, _rejecting(bodies, {"response_format"}))
    assert llm.chat_json("sys", "flaky") is None
    assert _sent(bodies) == [RF | RE, RF, RE]  # the last answered HTTP 500
    assert (llm.calls, llm.failed) == (1, 1)
    assert llm.chat_json("sys", "short") == {"a": 1}
    assert _sent(bodies[3:4]) == [RF | RE]
