"""Semantic Scholar Graph API source: batch ID lookup and title match."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar

import httpx

from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.model import SentQuery, SourceName, SourceRecord
from arrcheck.refs.normalize import extract_doi
from arrcheck.refs.sources.base import HttpSource, SourceError

_API = "https://api.semanticscholar.org/graph/v1/paper"
_FIELDS = "title,authors,year,venue,publicationVenue,externalIds,journal,url"
_BATCH = 500


def _name(obj: Any) -> str:
    return (obj.get("name") or "") if isinstance(obj, dict) else ""


def _record(paper: dict[str, Any]) -> SourceRecord:
    ext = paper.get("externalIds") or {}
    year = paper.get("year")
    return SourceRecord(
        source="semantic_scholar",
        identifier=str(paper.get("paperId") or ""),
        title=paper.get("title") or "",
        authors=[a["name"] for a in paper.get("authors") or [] if a.get("name")],
        year=year if isinstance(year, int) else None,
        venue=_name(paper.get("publicationVenue"))
        or paper.get("venue")
        or _name(paper.get("journal")),
        doi=extract_doi(ext.get("DOI") or ""),
        arxiv_id=ext.get("ArXiv") or "",
        url=paper.get("url") or "",
    )


def _batch(size: int, body: Any) -> list[SourceRecord | None]:
    """One record (None: unknown ID) per requested ID, in request order."""
    if not isinstance(body, list) or len(body) != size:
        raise SourceError("bad_response", "S2 batch: unexpected body")
    return [_record(p) if isinstance(p, dict) else None for p in body]


def _matches(body: Any) -> list[SourceRecord]:
    if body is None:
        return []
    if not isinstance(body, dict):
        raise SourceError("bad_response", "S2 match: unexpected body")
    return [_record(p) for p in body.get("data") or [] if isinstance(p, dict)]


class SemanticScholarSource(HttpSource):
    name: ClassVar[SourceName] = "semantic_scholar"

    def __init__(
        self,
        *,
        cache: ResponseCache | None,
        api_key: str | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if api_key is None:
            api_key = os.environ.get("S2_API_KEY")
        super().__init__(
            cache=cache,
            # Semantic Scholar rate-limits per API key, not per request
            # spacing: a 429 can come even after seconds idle, so a gap
            # longer than 1 s does not help.
            min_interval_s=1.0,
            client=client,
            sleep=sleep,
            headers={"x-api-key": api_key} if api_key else None,
        )

    def by_ids(
        self, dois: list[str], arxiv_ids: list[str]
    ) -> dict[str, SourceRecord | None]:
        keyed = [(f"doi:{d}", f"DOI:{d}") for d in dois]
        keyed += [(f"arxiv:{a}", f"ARXIV:{a}") for a in arxiv_ids]
        out: dict[str, SourceRecord | None] = {}
        for start in range(0, len(keyed), _BATCH):
            chunk = keyed[start : start + _BATCH]
            ids = [s2_id for _, s2_id in chunk]
            sent = [SentQuery(source=self.name, kind="id", query=i) for i in ids]
            records = self._post_json(
                f"{_API}/batch",
                {"fields": _FIELDS},
                {"ids": ids},
                sent=sent,
                parse=partial(_batch, len(chunk)),
            )
            for (key, _), record in zip(chunk, records, strict=True):
                out[key] = record
        return out

    def by_title(
        self, title: str, surname: str | None = None
    ) -> list[SourceRecord]:
        if not title:
            return []
        return self._get_json(
            f"{_API}/search/match",
            {"query": title, "fields": _FIELDS},
            sent=SentQuery(source=self.name, kind="title", query=title),
            parse=_matches,
        )
