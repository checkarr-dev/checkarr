"""arXiv export API source: ID lookup and title search over the Atom feed."""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import ClassVar

import httpx

from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.model import SentQuery, SourceName, SourceRecord
from arrcheck.refs.normalize import extract_arxiv_id, extract_doi, fold, strip_markup
from arrcheck.refs.sources.base import HttpSource, SourceError

_API = "https://export.arxiv.org/api/query"
_BATCH = 100
# Earlier versions fetched per ID: v1 and the latest ones before the current.
_MAX_EARLIER = 5
_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_WORD_RE = re.compile(r"\w+")
_ENTRY_VERSION_RE = re.compile(r"v(\d+)$")
_WS_RE = re.compile(r"\s+")
# Title words searched with the first author's surname: the longest content
# words, as most likely to survive a retitling in the title or abstract.
_AUTHOR_SEARCH_WORDS = 4
# Function words longer than three letters (shorter words are skipped anyway).
_FUNCTION_WORDS = frozenset(
    {"from", "with", "that", "this", "into", "over", "under", "their", "using"}
)
# Titles per batched search (`ti:"A" OR ti:"B" ...`) and the results asked for.
# A batch whose total exceeds the results returned is not used: its titles are
# then searched one by one, so a common phrase cannot crowd out other titles.
_TITLE_BATCH = 10
_BATCH_MAX_RESULTS = 100
_OPENSEARCH_TOTAL = "{http://a9.com/-/spec/opensearch/1.1/}totalResults"
# Words arXiv's phrase search may skip (its stop words, and more: a longer list
# only lets more records answer a title, which the title comparison then sorts).
_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "if", "in", "into", "is", "it", "its", "no", "not", "of", "on", "or",
        "our", "such", "that", "the", "their", "then", "there", "these", "they",
        "this", "to", "via", "was", "we", "will", "with",
    }
)


def _text(entry: ET.Element, path: str) -> str:
    return _WS_RE.sub(" ", entry.findtext(path, "", _NS)).strip()


def _records(entry: ET.Element) -> list[SourceRecord]:
    """Main record plus a journal_ref record; [] for error/ID-less entries."""
    title = _text(entry, "atom:title")
    arxiv_id = extract_arxiv_id(_text(entry, "atom:id"))
    if not arxiv_id or title == "Error":
        return []
    published = _text(entry, "atom:published")[:4]
    main = SourceRecord(
        source="arxiv",
        identifier=arxiv_id,
        title=title,
        authors=[
            n for a in entry.findall("atom:author", _NS) if (n := _text(a, "atom:name"))
        ],
        year=int(published) if published.isdecimal() else None,
        venue="arXiv",
        doi=extract_doi(_text(entry, "arxiv:doi")),
        arxiv_id=arxiv_id,
        url=f"https://arxiv.org/abs/{arxiv_id}",
    )
    journal_ref = _text(entry, "arxiv:journal_ref")
    if not journal_ref:
        return [main]
    years = _YEAR_RE.findall(journal_ref)
    extra = main.model_copy(
        update={
            "identifier": f"{arxiv_id}#journal_ref",
            "venue": journal_ref,
            "year": int(years[-1]) if years else None,
        }
    )
    return [main, extra]


def _is_error(entry: ET.Element) -> bool:
    return _text(entry, "atom:title") == "Error"


def _entries(text: str) -> list[ET.Element]:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise SourceError("bad_response", "arXiv: invalid Atom") from exc
    return root.findall("atom:entry", _NS)


def _parse(text: str | None) -> tuple[list[list[SourceRecord]], bool]:
    """Records per entry, and whether the feed held an arXiv Error entry."""
    if text is None:
        return [], False
    entries = _entries(text)
    records = [r for e in entries if (r := _records(e))]
    return records, any(_is_error(e) for e in entries)


def _versioned(text: str | None) -> tuple[list[tuple[SourceRecord, int]], bool]:
    """Main record and version number per entry, and whether the feed held an
    arXiv Error entry."""
    if text is None:
        return [], False
    entries = _entries(text)
    out: list[tuple[SourceRecord, int]] = []
    for entry in entries:
        records = _records(entry)
        version = _ENTRY_VERSION_RE.search(_text(entry, "atom:id"))
        if records and version:
            out.append((records[0], int(version.group(1))))
    return out, any(_is_error(e) for e in entries)


def _earlier(latest: int) -> list[int]:
    """Version numbers to fetch before ``latest``: v1 and the latest others."""
    return sorted({1, *range(max(2, latest - _MAX_EARLIER + 1), latest)} - {latest})


def _search_records(text: str | None) -> list[SourceRecord]:
    """Title-search records; an Error entry is a failed lookup, not "no match"."""
    records, error = _parse(text)
    if error:
        raise SourceError("bad_response", "arXiv: search answered with an Error entry")
    return [r for recs in records for r in recs]


def _batch_records(text: str | None) -> tuple[list[SourceRecord], int, int]:
    """Records of a batched title search, the number of entries, and the
    feed's total number of matches."""
    if text is None:
        return [], 0, 0
    records = _search_records(text)
    root = ET.fromstring(text)
    total = (root.findtext(_OPENSEARCH_TOTAL) or "").strip()
    entries = len(root.findall("atom:entry", _NS))
    return records, entries, int(total) if total.isdecimal() else entries


def _phrase(title: str) -> str:
    return " ".join(_WORD_RE.findall(strip_markup(title)))


def _words(text: str) -> set[str]:
    """Folded words of ``text``."""
    return set(_WORD_RE.findall(fold(strip_markup(text))))


def _same_stem(word: str, other: str) -> bool:
    """Whether two words may share a stem: their first letters agree, up to
    three (fewer for short words). Looser than any stemmer, on purpose."""
    n = max(1, min(4, len(word), len(other)) - 1)
    return word[:n] == other[:n]


def _may_answer(title_words: set[str], record_words: set[str]) -> bool:
    """Whether arXiv's phrase search for a title may have matched a record.

    The search skips stop words and matches word stems ("learned" finds
    "Learning"), so this test is looser: every other title word only needs
    a record word with the same first letters. It may let in records the
    search would not match (the title comparison later drops them), so that
    it does not miss records the search would match.
    """
    needed = title_words - _STOP_WORDS or title_words
    return all(any(_same_stem(w, r) for r in record_words) for w in needed)


class ArxivSource(HttpSource):
    name: ClassVar[SourceName] = "arxiv"

    def __init__(
        self,
        *,
        cache: ResponseCache | None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(
            cache=cache, min_interval_s=3.0, client=client, sleep=sleep, clock=clock
        )
        # Title-search answers from batched searches, by the title as passed.
        self._prefetched: dict[str, list[SourceRecord]] = {}

    def by_ids(
        self, dois: list[str], arxiv_ids: list[str]
    ) -> dict[str, SourceRecord | None]:
        out: dict[str, SourceRecord | None] = {}
        for start in range(0, len(arxiv_ids), _BATCH):
            out.update(self._lookup(arxiv_ids[start : start + _BATCH]))
        return out

    def _lookup(self, chunk: list[str]) -> dict[str, SourceRecord | None]:
        sent = [SentQuery(source=self.name, kind="id", query=a) for a in chunk]
        records, error = self._get_text(
            _API,
            {"id_list": ",".join(chunk), "max_results": len(chunk)},
            sent=sent,
            parse=_parse,
        )
        if error and len(chunk) > 1:
            # One malformed ID makes arXiv answer the whole list with a lone
            # Error entry; retry each ID so only the bad one maps to None.
            out: dict[str, SourceRecord | None] = {}
            for a in chunk:
                out.update(self._lookup([a]))
            return out
        found = {recs[0].arxiv_id: recs[0] for recs in records}
        return {
            f"arxiv:{a}": found.get(extract_arxiv_id(f"arXiv:{a}") or a)
            for a in chunk
        }

    def older_versions(self, arxiv_ids: list[str]) -> dict[str, list[SourceRecord]]:
        """Records of earlier versions per arXiv ID (at most `_MAX_EARLIER`).

        Other databases list only the current version's metadata, but a
        citation may copy an earlier version's authors or title. One call reads
        each ID's current version number, a second fetches the earlier ones.
        """
        latest = [
            found
            for start in range(0, len(arxiv_ids), _BATCH)
            for found in self._versioned_lookup(arxiv_ids[start : start + _BATCH])
        ]
        out: dict[str, list[SourceRecord]] = {r.arxiv_id: [] for r, _ in latest}
        wanted = [f"{r.arxiv_id}v{k}" for r, n in latest for k in _earlier(n)]
        for start in range(0, len(wanted), _BATCH):
            for r, k in self._versioned_lookup(wanted[start : start + _BATCH]):
                versioned = f"{r.arxiv_id}v{k}"
                out.setdefault(r.arxiv_id, []).append(
                    r.model_copy(
                        update={
                            "identifier": versioned,
                            "url": f"https://arxiv.org/abs/{versioned}",
                        }
                    )
                )
        return out

    def _versioned_lookup(self, chunk: list[str]) -> list[tuple[SourceRecord, int]]:
        sent = [SentQuery(source=self.name, kind="id", query=a) for a in chunk]
        found, error = self._get_text(
            _API,
            {"id_list": ",".join(chunk), "max_results": len(chunk)},
            sent=sent,
            parse=_versioned,
        )
        if error and len(chunk) > 1:
            # As in `_lookup`: retry each ID so one bad ID loses only itself.
            return [x for a in chunk for x in self._versioned_lookup([a])]
        return found

    def prefetch_titles(self, titles: list[str]) -> None:
        """Search the titles in batches of `_TITLE_BATCH`, one request each.

        The batch holds every record any of its phrases matched, so a title's
        answer is the records it may have matched (`_may_answer`), a superset
        of what its own search would return. `by_title` then answers those
        titles without a request. A batch whose matches do not all fit in one
        answer is left out, and its titles are searched one by one.
        """
        pending = [
            t for t in dict.fromkeys(titles) if t not in self._prefetched and _phrase(t)
        ]
        for start in range(0, len(pending), _TITLE_BATCH):
            batch = pending[start : start + _TITLE_BATCH]
            records, entries, total = self._get_text(
                _API,
                {
                    "search_query": " OR ".join(f'ti:"{_phrase(t)}"' for t in batch),
                    "max_results": _BATCH_MAX_RESULTS,
                },
                sent=[SentQuery(source=self.name, kind="title", query=t) for t in batch],
                parse=_batch_records,
            )
            if total > entries:
                continue
            words = [(_words(r.title), r) for r in records]
            for title in batch:
                need = _words(title)
                self._prefetched[title] = [r for w, r in words if _may_answer(need, w)]

    def by_title(
        self, title: str, surname: str | None = None
    ) -> list[SourceRecord]:
        if title in self._prefetched:
            return list(self._prefetched[title])
        words = _phrase(title)
        if not words:
            return []
        return self._get_text(
            _API,
            {"search_query": f'ti:"{words}"', "max_results": 5},
            sent=SentQuery(source=self.name, kind="title", query=title),
            parse=_search_records,
        )

    def by_author_words(self, title: str, surname: str) -> list[SourceRecord]:
        """Papers by ``surname`` whose metadata (title, abstract) holds the
        longest words of ``title``.

        arXiv's title search sees only the current version's title; this finds
        a paper retitled after the version a citation copies.
        """
        name = "_".join(_WORD_RE.findall(fold(surname)))
        words = sorted(
            {
                w
                for w in _WORD_RE.findall(fold(strip_markup(title)))
                if len(w) > 3 and w not in _FUNCTION_WORDS and not w.isdigit()
            },
            key=lambda w: (-len(w), w),
        )[:_AUTHOR_SEARCH_WORDS]
        if not name or not words:
            return []
        query = " AND ".join([f"au:{name}", *(f"all:{w}" for w in words)])
        return self._get_text(
            _API,
            {"search_query": query, "max_results": 5},
            sent=SentQuery(source=self.name, kind="title+surname", query=query),
            parse=_search_records,
        )
