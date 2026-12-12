"""Read JSON replies from language models and estimate token counts."""

from __future__ import annotations

import json
import re
from typing import Any

__all__ = ["CHARS_PER_TOKEN_ESTIMATE", "estimate_tokens", "parse_json_response"]

# A rough average for English text; used where no tokenizer is available.
CHARS_PER_TOKEN_ESTIMATE = 4

_FENCE_RE = re.compile(r"```(?:json)?(.*?)```", re.DOTALL | re.IGNORECASE)


def estimate_tokens(n_chars: int) -> int:
    """Rough token count for text of ``n_chars`` characters, rounded up."""
    return -(-n_chars // CHARS_PER_TOKEN_ESTIMATE)


class _DuplicateKeyError(ValueError):
    pass


def _object_with_unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` that refuses to let a repeated key replace an earlier value."""
    obj: dict[str, Any] = {}
    for name, value in pairs:
        if name in obj:
            raise _DuplicateKeyError(f"duplicate object key {name!r}")
        obj[name] = value
    return obj


def parse_json_response(text: str) -> tuple[Any | None, str | None]:
    """Parse a JSON completion, tolerating a Markdown code fence around it.

    An object that repeats a key is rejected rather than resolved to its last
    value. Returns ``(value, None)`` or ``(None, error_detail)``.
    """
    stripped = text.strip()
    candidates = [stripped]
    fenced = _FENCE_RE.search(stripped)
    if fenced:
        candidates.append(fenced.group(1).strip())
    error = "empty response"
    for candidate in candidates:
        try:
            return json.loads(candidate, object_pairs_hook=_object_with_unique_keys), None
        except _DuplicateKeyError as exc:
            return None, str(exc)
        except json.JSONDecodeError as exc:
            error = f"{exc.msg} at line {exc.lineno} column {exc.colno}"
    return None, error
