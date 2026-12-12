"""DBLP publication search source (title lookup) and author name forms."""

from __future__ import annotations

import contextlib
import re
import time
from collections.abc import Callable
from typing import Any, ClassVar

import httpx

from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.model import SentQuery, SourceName, SourceRecord
from arrcheck.refs.normalize import extract_arxiv_id, extract_doi, parse_name
from arrcheck.refs.sources.base import HttpSource, SourceError

_API = "https://dblp.org/search/publ/api"
_SPARQL = "https://sparql.dblp.org/sparql"
_CORR_VOLUME_RE = re.compile(r"^abs/(\d{4}\.\d{4,5})$")
# The title's first word (a run of letters and digits, no space or colon after
# it) with what precedes it, e.g. a quote.
_FIRST_WORD_RE = re.compile(r"^(\W*)([^\W_]+)")
# Names of the creators of works whose title starts with ``prefix`` and folds
# to ``key`` (lower case, ASCII letters and digits only: case, punctuation and
# DBLP's final period do not count). The sub-select filters titles before the
# author join; joined first, a common first word takes over 15 s.
_NAME_FORMS_QUERY = """PREFIX d: <https://dblp.org/rdf/schema#>
SELECT DISTINCT ?a ?n WHERE {{
  {{ SELECT DISTINCT ?p WHERE {{
    ?p d:title ?t .
    FILTER(STRSTARTS(?t, "{prefix}"))
    FILTER(REPLACE(LCASE(STR(?t)), "[^a-z0-9]", "") = "{key}")
  }} }}
  ?p d:authoredBy ?a .
  ?a d:creatorName ?n
}}"""

# Works whose title starts with ``prefix`` and folds to ``key`` (as above): one
# row per author signature, with title, year, venue and an electronic edition
# (a DOI or arXiv link); rows are grouped per work in Python. Aggregating in
# SPARQL (GROUP BY, SAMPLE, GROUP_CONCAT) makes the query take ~30 s instead
# of ~0.3 s. Works without authors (proceedings volumes) are left out. DBLP's
# search API serves a bot check to scripts; its SPARQL endpoint does not.
_TITLE_QUERY = """PREFIX d: <https://dblp.org/rdf/schema#>
SELECT ?p ?t ?y ?v ?e ?o ?n WHERE {{
  {{ SELECT DISTINCT ?p WHERE {{
    ?p d:title ?t0 .
    FILTER(STRSTARTS(?t0, "{prefix}"))
    FILTER(REPLACE(LCASE(STR(?t0)), "[^a-z0-9]", "") = "{key}")
  }} LIMIT 20 }}
  ?p d:title ?t ; d:hasSignature ?s .
  ?s d:signatureOrdinal ?o ; d:signatureDblpName ?n .
  OPTIONAL {{ ?p d:yearOfPublication ?y }}
  OPTIONAL {{ ?p d:publishedIn ?v }}
  OPTIONAL {{ ?p d:primaryDocumentPage ?e }}
}}"""
_REC_PREFIX = "https://dblp.org/rec/"
# Failures that stop SPARQL for the rest of the run.
_SPARQL_TRIP_KINDS = frozenset({"rate_limited", "timeout", "network", "blocked"})


def _authors(info: dict[str, Any]) -> list[str]:
    raw = (info.get("authors") or {}).get("author") or []
    items = raw if isinstance(raw, list) else [raw]
    return [a["text"] for a in items if isinstance(a, dict) and a.get("text")]


def _arxiv_id(info: dict[str, Any], ee: str) -> str:
    found = extract_arxiv_id(ee)
    if found:
        return found
    if info.get("venue") == "CoRR":
        match = _CORR_VOLUME_RE.match(str(info.get("volume") or ""))
        if match:
            return match.group(1)
    return ""


def _record(info: dict[str, Any]) -> SourceRecord:
    ee_raw = info.get("ee") or ""
    ee = " ".join(ee_raw) if isinstance(ee_raw, list) else str(ee_raw)
    year = str(info.get("year") or "")
    venue = info.get("venue") or ""
    return SourceRecord(
        source="dblp",
        identifier=info.get("key") or "",
        title=(info.get("title") or "").removesuffix("."),
        authors=_authors(info),
        year=int(year) if year.isdecimal() else None,
        venue=" ".join(venue) if isinstance(venue, list) else venue,
        doi=extract_doi(str(info.get("doi") or ""), ee),
        arxiv_id=_arxiv_id(info, ee),
        url=info.get("url") or "",
    )


def _hits(body: Any) -> list[SourceRecord]:
    if body is None:
        return []
    try:
        hits = body["result"]["hits"].get("hit") or []
    except (KeyError, TypeError, AttributeError) as exc:
        raise SourceError("bad_response", "DBLP: unexpected body") from exc
    return [
        _record(h["info"])
        for h in hits
        if isinstance(h, dict) and isinstance(h.get("info"), dict)
    ]


def _literal(text: str) -> str:
    """``text`` escaped for a double-quoted SPARQL string."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _creators(body: Any) -> list[list[str]]:
    if body is None:
        raise SourceError("bad_response", "DBLP SPARQL: no results body")
    names: dict[str, list[str]] = {}
    for binding in body["results"]["bindings"]:
        names.setdefault(binding["a"]["value"], []).append(binding["n"]["value"])
    return list(names.values())


def _value(binding: dict[str, Any], name: str) -> str:
    return str((binding.get(name) or {}).get("value") or "")


def _sparql_records(body: Any) -> list[SourceRecord]:
    """One record per work from rows of one author signature each."""
    if body is None:
        raise SourceError("bad_response", "DBLP SPARQL: no results body")
    works: dict[str, tuple[dict[str, Any], dict[int, str], list[str]]] = {}
    for b in body["results"]["bindings"]:
        _, names, ees = works.setdefault(_value(b, "p"), (b, {}, []))
        order = _value(b, "o")
        names[int(order) if order.isdecimal() else 0] = _value(b, "n")
        if (ee := _value(b, "e")) and ee not in ees:
            ees.append(ee)
    out = []
    for uri, (b, names, ees) in works.items():
        year, ee = _value(b, "y"), " ".join(ees)
        out.append(
            SourceRecord(
                source="dblp",
                identifier=uri.removeprefix(_REC_PREFIX),
                title=_value(b, "t").removesuffix("."),
                authors=[names[k] for k in sorted(names)],
                year=int(year) if year.isdecimal() else None,
                venue=_value(b, "v"),
                doi=extract_doi(ee),
                arxiv_id=extract_arxiv_id(ee),
                url=uri,
            )
        )
    return out


def _title_filter(title: str) -> tuple[list[str], str] | None:
    """SPARQL prefixes (the first word as written, then capitalised if that
    differs; escaped) and folded key for ``title``."""
    key = re.sub(r"[^a-z0-9]", "", title.lower())
    first = _FIRST_WORD_RE.match(title)
    if not key or first is None:
        return None
    lead, word = first.groups()
    prefixes = [lead + word]
    capitalised = lead + word[:1].upper() + word[1:]
    if capitalised != prefixes[0]:
        prefixes.append(capitalised)
    return [_literal(p) for p in prefixes], key


class DblpSource(HttpSource):
    name: ClassVar[SourceName] = "dblp"

    def __init__(
        self,
        *,
        cache: ResponseCache | None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(cache=cache, min_interval_s=1.0, client=client, sleep=sleep)
        # Set once the search API serves its bot check: later titles go
        # straight to SPARQL.
        self._search_blocked = False
        # Set once SPARQL refuses or times out: for the rest of the run only
        # cached SPARQL answers are used.
        self._sparql_down: SourceError | None = None

    def by_ids(
        self, dois: list[str], arxiv_ids: list[str]
    ) -> dict[str, SourceRecord | None]:
        return {}

    def by_title(
        self, title: str, surname: str | None = None
    ) -> list[SourceRecord]:
        """Records for ``title`` from the search API; when it is blocked, from
        SPARQL, which matches the whole title only (case and punctuation
        aside) and filters by ``surname`` locally instead of sending it."""
        if not title:
            return []
        if not self._search_blocked:
            query = f"{title} {surname}" if surname else title
            sent = SentQuery(
                source=self.name, kind="title+surname" if surname else "title", query=query
            )
            try:
                return self._get_json(
                    _API, {"q": query, "format": "json", "h": 10}, sent=sent, parse=_hits
                )
            except SourceError as exc:
                if exc.kind != "blocked":
                    raise
                self._search_blocked = True
        records = self._sparql_titles(title)
        if surname:
            records = [
                r for r in records if any(parse_name(a).last == surname for a in r.authors)
            ]
        return records

    def _sparql_titles(self, title: str) -> list[SourceRecord]:
        title = " ".join(title.split())
        found = _title_filter(title)
        if found is None:
            return []
        prefixes, key = found
        records: list[SourceRecord] = []
        # DBLP capitalises titles; citations often do not ("dense passage ...").
        for prefix in reversed(prefixes):
            records = self._sparql(
                {"query": _TITLE_QUERY.format(prefix=prefix, key=key), "format": "json"},
                SentQuery(source=self.name, kind="title", query=title),
                _sparql_records,
            )
            if records:
                break
        return records

    def _sparql(self, params: dict[str, Any], sent: SentQuery, parse: Any) -> Any:
        """One SPARQL query. After a refusal, timeout or network failure the
        endpoint is not asked again in this run: a cache miss raises that
        error without a request."""
        down = self._sparql_down
        with self.cache_only(down) if down is not None else contextlib.nullcontext():
            try:
                return self._get_json(_SPARQL, params, sent=sent, parse=parse)
            except SourceError as exc:
                if down is None and exc.kind in _SPARQL_TRIP_KINDS:
                    self._sparql_down = exc
                raise

    def name_forms(self, title: str) -> list[list[str]]:
        """All names DBLP lists for each author of the works titled ``title``.

        Asks DBLP's SPARQL endpoint, sending only the title. The query keeps
        titles starting with the title's first word (an index lookup; a
        case-insensitive scan takes seconds), as written and, if that finds
        nothing, capitalised; then compares them without case and
        punctuation. A title without ASCII letters or digits is not looked up.
        """
        title = " ".join(title.split())
        found = _title_filter(title)
        if found is None:
            return []
        prefixes, key = found
        forms: list[list[str]] = []
        for prefix in prefixes:
            forms = self._sparql(
                {"query": _NAME_FORMS_QUERY.format(prefix=prefix, key=key), "format": "json"},
                SentQuery(source=self.name, kind="title", query=title),
                _creators,
            )
            if forms:
                break
        return forms
