"""On-disk JSON response cache for reference sources."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

_DAY_S = 86400.0


def default_cache_dir() -> Path:
    """Return `CHECKARR_CACHE_DIR` or `~/.cache/checkarr/refs`."""
    env = os.environ.get("CHECKARR_CACHE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "checkarr" / "refs"


class ResponseCache:
    """Content-addressed JSON cache with a time-to-live."""

    def __init__(
        self,
        root: Path,
        ttl_days: float = 30.0,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.root = Path(root)
        self.ttl_s = ttl_days * _DAY_S
        self._now = now

    def _path(self, key_parts: Mapping[str, Any]) -> Path:
        canonical = json.dumps(key_parts, sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return self.root / key[:2] / f"{key}.json"

    def get(self, key_parts: Mapping[str, Any], ttl_days: float | None = None) -> Any | None:
        """Return the cached value, or None when missing, expired (after
        ``ttl_days`` when given, else the cache's time-to-live) or unreadable."""
        try:
            data = json.loads(self._path(key_parts).read_text(encoding="utf-8"))
            stored_at = float(data["stored_at"])
            value = data["value"]
        except (OSError, ValueError, TypeError, KeyError):
            return None
        ttl_s = self.ttl_s if ttl_days is None else ttl_days * _DAY_S
        if self._now() - stored_at > ttl_s:
            return None
        return value

    def put(self, key_parts: Mapping[str, Any], value: Any) -> None:
        """Store `value` atomically; concurrent writers of one key are safe."""
        path = self._path(key_parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"stored_at": self._now(), "value": value})
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, path)
        except PermissionError:
            # Windows: another thread holds the target open; that writer wins.
            Path(tmp).unlink(missing_ok=True)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
