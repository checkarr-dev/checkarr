"""Tests for the on-disk response cache."""

from __future__ import annotations

from pathlib import Path

from arrcheck.refs.cache import ResponseCache, default_cache_dir


class FakeNow:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


def test_cache_round_trip(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    key = {"source": "dblp", "url": "https://x", "params": {"q": "a"}}
    assert cache.get(key) is None
    cache.put(key, {"hits": [1, 2]})
    assert cache.get(key) == {"hits": [1, 2]}


def test_cache_expired_returns_none(tmp_path: Path) -> None:
    now = FakeNow()
    cache = ResponseCache(tmp_path, ttl_days=30.0, now=now)
    cache.put({"k": 1}, "v")
    now.t += 29 * 86400
    assert cache.get({"k": 1}) == "v"
    now.t += 2 * 86400
    assert cache.get({"k": 1}) is None
    cache.put({"k": 1}, "w")
    assert cache.get({"k": 1}) == "w"


def test_cache_corrupt_file_is_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    cache.put({"k": 1}, "v")
    (file,) = list(tmp_path.rglob("*.json"))
    file.write_text("{not json", encoding="utf-8")
    assert cache.get({"k": 1}) is None
    file.write_text('{"value": 1}', encoding="utf-8")
    assert cache.get({"k": 1}) is None
    cache.put({"k": 1}, "v2")
    assert cache.get({"k": 1}) == "v2"


def test_cache_key_order_independent(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    cache.put({"a": 1, "b": {"x": 1, "y": 2}}, "v")
    assert cache.get({"b": {"y": 2, "x": 1}, "a": 1}) == "v"


def test_default_cache_dir_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("CHECKARR_CACHE_DIR", raising=False)
    assert default_cache_dir() == Path.home() / ".cache" / "checkarr" / "refs"
    monkeypatch.setenv("CHECKARR_CACHE_DIR", str(tmp_path))
    assert default_cache_dir() == tmp_path


def test_put_replace_permission_error_is_lost_race(tmp_path: Path, monkeypatch) -> None:
    cache = ResponseCache(tmp_path)

    def deny(src, dst):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr("arrcheck.refs.cache.os.replace", deny)
    cache.put({"k": 1}, "v")
    assert list(tmp_path.rglob("*.tmp")) == []
    assert cache.get({"k": 1}) is None
