"""In-memory test double for the reference `Source` protocol."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from arrcheck.refs.model import SentQuery, SourceName, SourceRecord
from arrcheck.refs.sources.base import SourceError

TitleKey = str | tuple[str, str]


class FakeSource:
    """A `Source` answering from dictionaries instead of HTTP.

    ``by_title_map`` is keyed by the exact title queried, or by
    ``(title, surname)`` for a surname re-query (no fallback to the plain title).
    ``ids`` is keyed ``doi:<doi>`` / ``arxiv:<id>``; a handled ID absent from it
    answers ``None`` (does not exist). ``handles`` lists the ID types (``doi``,
    ``arxiv``) this source resolves; others get no key in the ``by_ids`` result.
    ``error``, when set, is raised by every call after the query is recorded;
    ``id_error`` only by ``by_ids``, ``prefix_error`` only by ``prefix_registered``.
    ``crossref_prefixes``, when given, adds a ``prefix_registered(prefix)`` method
    (as on `CrossrefSource`) answering whether the prefix is in the set.
    ``arxiv_versions``, when given, adds an ``older_versions(arxiv_ids)`` method
    (as on `ArxivSource`) answering each ID's records from the mapping, or
    raising ``older_error`` when set.
    ``name_forms_map``, when given, adds a ``name_forms(title)`` method (as on
    `DblpSource`) answering the title's creators' name forms from the mapping,
    or raising ``forms_error`` when set.
    ``author_words_map``, when given, adds a ``by_author_words(title, surname)``
    method (as on `ArxivSource`) answering from the mapping keyed by both.
    ``cached`` answers as from a cache: no request and no sent query recorded.
    """

    def __init__(
        self,
        name: SourceName,
        *,
        by_title_map: Mapping[TitleKey, list[SourceRecord]] | None = None,
        ids: Mapping[str, SourceRecord | None] | None = None,
        handles: Iterable[str] = (),
        error: SourceError | None = None,
        id_error: SourceError | None = None,
        prefix_error: SourceError | None = None,
        crossref_prefixes: set[str] | None = None,
        arxiv_versions: Mapping[str, list[SourceRecord]] | None = None,
        older_error: SourceError | None = None,
        name_forms_map: Mapping[str, list[list[str]]] | None = None,
        forms_error: SourceError | None = None,
        author_words_map: Mapping[tuple[str, str], list[SourceRecord]] | None = None,
        cached: bool = False,
    ) -> None:
        self.name: SourceName = name
        self.by_title_map: dict[TitleKey, list[SourceRecord]] = dict(by_title_map or {})
        self.ids: dict[str, SourceRecord | None] = dict(ids or {})
        self.handles: set[str] = set(handles)
        self.error = error
        self.id_error = id_error
        self.prefix_error = prefix_error
        self.crossref_prefixes = crossref_prefixes
        self.cached = cached
        if crossref_prefixes is not None:
            self.prefix_registered = self._prefix_registered
        self.arxiv_versions = dict(arxiv_versions or {})
        self.older_error = older_error
        if arxiv_versions is not None:
            self.older_versions = self._older_versions
        self.name_forms_map = dict(name_forms_map or {})
        self.forms_error = forms_error
        if name_forms_map is not None:
            self.name_forms = self._name_forms
        self.author_words_map = dict(author_words_map or {})
        if author_words_map is not None:
            self.by_author_words = self._by_author_words
        self.title_calls: list[tuple[str, str | None]] = []
        self.id_calls: list[tuple[list[str], list[str]]] = []
        self.prefix_calls: list[str] = []
        self.older_calls: list[list[str]] = []
        self.forms_calls: list[str] = []
        self.author_calls: list[tuple[str, str]] = []
        self._requests = 0
        self._sent: list[SentQuery] = []

    @property
    def requests(self) -> int:
        return self._requests

    @property
    def sent(self) -> list[SentQuery]:
        return list(self._sent)

    def _ask(self, queries: list[SentQuery]) -> None:
        if queries and not self.cached:
            self._requests += 1
            self._sent.extend(queries)

    def by_ids(
        self, dois: list[str], arxiv_ids: list[str]
    ) -> dict[str, SourceRecord | None]:
        keys = [f"doi:{d}" for d in dois] if "doi" in self.handles else []
        keys += [f"arxiv:{a}" for a in arxiv_ids] if "arxiv" in self.handles else []
        self.id_calls.append((list(dois), list(arxiv_ids)))
        self._ask(
            [SentQuery(source=self.name, kind="id", query=k.split(":", 1)[1]) for k in keys]
        )
        error = self.error or self.id_error
        if error is not None:
            raise error
        return {k: self.ids.get(k) for k in keys}

    def by_title(self, title: str, surname: str | None = None) -> list[SourceRecord]:
        self.title_calls.append((title, surname))
        self._ask(
            [
                SentQuery(
                    source=self.name,
                    kind="title+surname" if surname else "title",
                    query=f"{title} {surname}" if surname else title,
                )
            ]
        )
        if self.error is not None:
            raise self.error
        key: TitleKey = (title, surname) if surname else title
        return list(self.by_title_map.get(key, []))

    def _prefix_registered(self, prefix: str) -> bool:
        self.prefix_calls.append(prefix)
        self._ask([SentQuery(source=self.name, kind="id", query=f"prefix:{prefix}")])
        error = self.prefix_error or self.error
        if error is not None:
            raise error
        return prefix in (self.crossref_prefixes or set())

    def _older_versions(self, arxiv_ids: list[str]) -> dict[str, list[SourceRecord]]:
        self.older_calls.append(list(arxiv_ids))
        self._ask([SentQuery(source=self.name, kind="id", query=a) for a in arxiv_ids])
        error = self.older_error or self.error
        if error is not None:
            raise error
        return {a: list(self.arxiv_versions.get(a, [])) for a in arxiv_ids}

    def _by_author_words(self, title: str, surname: str) -> list[SourceRecord]:
        self.author_calls.append((title, surname))
        self._ask(
            [SentQuery(source=self.name, kind="title+surname", query=f"{title} {surname}")]
        )
        if self.error is not None:
            raise self.error
        return list(self.author_words_map.get((title, surname), []))

    def _name_forms(self, title: str) -> list[list[str]]:
        self.forms_calls.append(title)
        self._ask([SentQuery(source=self.name, kind="title", query=title)])
        error = self.forms_error or self.error
        if error is not None:
            raise error
        return [list(names) for names in self.name_forms_map.get(title, [])]


def fake_sources(*, error: SourceError | None = None) -> list[FakeSource]:
    """One FakeSource per source name, each answering the Attention paper by title."""
    record = SourceRecord(
        source="semantic_scholar",
        identifier="s2:1",
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer"],
        year=2017,
        venue="NeurIPS",
    )
    return [
        FakeSource(
            name,  # type: ignore[arg-type]
            by_title_map={"Attention Is All You Need": [record.model_copy(update={"source": name})]},
            error=error,
        )
        for name in ("semantic_scholar", "dblp", "crossref", "arxiv")
    ]
