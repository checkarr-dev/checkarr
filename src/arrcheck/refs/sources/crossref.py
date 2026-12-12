"""Crossref REST API source: DOI lookup and bibliographic title search."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any, ClassVar

import httpx

from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.model import SentQuery, SourceName, SourceRecord
from arrcheck.refs.normalize import extract_doi, strip_markup
from arrcheck.refs.sources.base import HttpSource, SourceError

_API = "https://api.crossref.org/works"
_PREFIXES = "https://api.crossref.org/prefixes"
_DATE_FIELDS = ("published-print", "published-online", "issued")


def _first(value: Any) -> str:
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value or "")


def _author(author: Any) -> str:
    if not isinstance(author, dict):
        return ""
    full = " ".join(p for p in (author.get("given"), author.get("family")) if p)
    return full or author.get("name") or ""


def _year(work: dict[str, Any]) -> int | None:
    for field in _DATE_FIELDS:
        try:
            year = work[field]["date-parts"][0][0]
        except (KeyError, IndexError, TypeError):
            continue
        if isinstance(year, int):
            return year
    return None


def _record(work: dict[str, Any]) -> SourceRecord:
    doi = str(work.get("DOI") or "")
    event = work.get("event")
    return SourceRecord(
        source="crossref",
        identifier=doi,
        title=strip_markup(_first(work.get("title"))),
        authors=[n for n in map(_author, work.get("author") or []) if n],
        year=_year(work),
        venue=_first(work.get("container-title"))
        or (str(event.get("name") or "") if isinstance(event, dict) else ""),
        doi=extract_doi(doi),
        url=str(work.get("URL") or ""),
    )


def _message(body: Any) -> dict[str, Any]:
    msg = body.get("message") if isinstance(body, dict) else None
    if not isinstance(msg, dict):
        raise SourceError("bad_response", "Crossref: unexpected body")
    return msg


def _work(body: Any) -> SourceRecord | None:
    """The work of a DOI lookup; None when the DOI is unknown (404)."""
    return None if body is None else _record(_message(body))


def _registered(body: Any) -> bool:
    """Whether a prefix lookup found the prefix (404: not registered)."""
    if body is None:
        return False
    _message(body)  # a 200 of another shape is no answer
    return True


def _items(body: Any) -> list[SourceRecord]:
    if body is None:
        return []
    return [_record(w) for w in _message(body).get("items") or [] if isinstance(w, dict)]


class CrossrefSource(HttpSource):
    name: ClassVar[SourceName] = "crossref"

    def __init__(
        self,
        *,
        cache: ResponseCache | None,
        mailto: str | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if mailto is None:
            mailto = os.environ.get("CHECKARR_MAILTO")
        self._mailto = mailto
        super().__init__(
            cache=cache,
            min_interval_s=1.0,
            client=client,
            sleep=sleep,
            extra_params={"mailto": mailto} if mailto else None,
        )

    def by_ids(
        self, dois: list[str], arxiv_ids: list[str]
    ) -> dict[str, SourceRecord | None]:
        out: dict[str, SourceRecord | None] = {}
        for doi in dois:
            out[f"doi:{doi}"] = self._get_json(
                f"{_API}/{doi}",
                {},
                sent=SentQuery(source=self.name, kind="id", query=doi),
                parse=_work,
            )
        return out

    def prefix_registered(self, prefix: str) -> bool:
        """Whether Crossref registers DOIs under ``prefix`` (DataCite DOIs: False)."""
        return self._get_json(
            f"{_PREFIXES}/{prefix}",
            {},
            sent=SentQuery(source=self.name, kind="id", query=f"prefix:{prefix}"),
            parse=_registered,
        )

    def by_title(
        self, title: str, surname: str | None = None
    ) -> list[SourceRecord]:
        if not title:
            return []
        return self._get_json(
            _API,
            {"query.bibliographic": title, "rows": 5},
            sent=SentQuery(source=self.name, kind="title", query=title),
            parse=_items,
        )
