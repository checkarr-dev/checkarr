"""Verify cited references against scholarly sources."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Literal
from urllib.parse import urlsplit

from arrcheck.refs.compare import (
    STOPWORDS,
    author_overlap,
    compare_authors,
    compare_title,
    compare_venue,
    compare_year,
)
from arrcheck.refs.kind import cited_link, cited_links, non_paper_reason
from arrcheck.refs.links import LinkCheck, Links
from arrcheck.refs.model import (
    SEVERITY,
    CitedRef,
    DiffKind,
    DiffStatus,
    FieldDiff,
    LinkVerdict,
    ReferenceResult,
    RefStatus,
    SentQuery,
    SourceName,
    SourceRecord,
    TitleLevel,
)
from arrcheck.refs.normalize import compact, parse_name, title_tokens
from arrcheck.refs.sources.base import Source, SourceError
from arrcheck.schemas import StrictModel

_SOURCE_ORDER: tuple[SourceName, ...] = (
    "semantic_scholar",
    "dblp",
    "crossref",
    "arxiv",
)
_PRIMARY: frozenset[SourceName] = frozenset({"semantic_scholar", "dblp"})
_FALLBACK: frozenset[SourceName] = frozenset({"crossref", "arxiv"})
# NOT_FOUND needs these to have answered without error. DBLP is optional: it
# often serves a bot-check page, and its failure alone must not hide a miss.
_REQUIRED_FOR_NOT_FOUND: frozenset[SourceName] = frozenset(
    {"semantic_scholar", "crossref", "arxiv"}
)
_RANK = {level: i for i, level in enumerate(TitleLevel)}
_SAME_TITLE = frozenset({TitleLevel.L0, TitleLevel.L1})
# A title-search record by none of the cited authors (or listing no authors)
# and more than this many years off the cited year is another paper with the
# same title, or a reprint that cannot confirm the cited authors.
_FAR_YEARS = 3
_ARXIV_VERSION_RE = re.compile(r"v\d+$")
# A source failing with one of these is not called again during the run.
_TRIP_KINDS = frozenset({"network", "timeout", "rate_limited", "blocked"})
_UNREGISTERED = "DOI not registered with Crossref; existence not checked"
# An acronym glued to a lower-case word ("LLMbased"): a PDF line break may have
# eaten the hyphen, and search engines treat the result as one unknown word.
_GLUED_ACRONYM_RE = re.compile(r"\b([A-Z]{2,})([a-z]{3,})\b")
# A version number split after its dot ("Qwen2. 5-vl"): BibTeX exports from
# Google Scholar print it so, and search engines read two separate tokens.
_SPLIT_VERSION_RE = re.compile(r"(\d)\. (\d)")


def _hyphenated_title(title: str) -> str | None:
    """The title with "LLMbased" written "LLM-based", or None if nothing changes."""
    fixed = _GLUED_ACRONYM_RE.sub(r"\1-\2", title)
    return fixed if fixed != title else None


def _alternative_titles(ref: CitedRef) -> list[str]:
    """Titles to search when the cited one finds nothing: with the hyphens put
    back that joining PDF lines dropped, with glued acronyms hyphenated, and
    with split version numbers ("2. 5") closed."""
    out: list[str] = []
    candidates = (
        ref.title_hyphenated,
        _hyphenated_title(ref.title),
        _SPLIT_VERSION_RE.sub(r"\1.\2", ref.title),
    )
    for title in candidates:
        if title and title != ref.title and title not in out:
            out.append(title)
    return out


class VerifyOutcome(StrictModel):
    results: list[ReferenceResult]
    requests: int
    sent: list[SentQuery]


# --- pairing -----------------------------------------------------------------


def pair_bib_with_pdf(
    bib: list[CitedRef], pdf: list[CitedRef]
) -> tuple[list[CitedRef], list[CitedRef]]:
    """Split bib entries into cited (paired with a PDF entry) and not cited.

    Returns ``(to_verify, not_cited)``. Paired bib entries take the PDF entry's
    location; unpaired PDF entries are verified as they are. A bib entry pairs
    only through its title, so one without a title counts as not cited (if it is
    cited, its PDF entry is verified unpaired). Without a PDF reference list no
    bib entry can be confirmed as cited, and the .bib is never looked up whole.

    Titles equal to a parsed PDF title pair first; then titles of three or more
    words pair with the PDF entry text holding them, longest title first, so
    "Learning to Rank" cannot take the entry of "Learning to Rank Documents".
    """
    if not pdf:
        return [], list(bib)
    raws = [compact(title_tokens(p.raw, from_pdf=True)) for p in pdf]
    titles = [compact(title_tokens(p.title, from_pdf=True)) for p in pdf]
    paired: set[int] = set()
    match: dict[int, int] = {}  # bib index -> PDF index
    needles: dict[int, str] = {}  # long bib titles left for the raw-text pass
    for b, entry in enumerate(bib):
        tokens = title_tokens(entry.title)
        if not tokens:
            continue
        needle = compact(tokens)
        exact = next(
            (i for i in range(len(pdf)) if i not in paired and needle == titles[i]),
            None,
        )
        if exact is not None:
            paired.add(exact)
            match[b] = exact
        elif len(tokens) >= 3:
            needles[b] = needle
    for b in sorted(needles, key=lambda b: -len(needles[b])):
        found = next(
            (i for i in range(len(pdf)) if i not in paired and needles[b] in raws[i]),
            None,
        )
        if found is not None:
            paired.add(found)
            match[b] = found
    to_verify: list[CitedRef] = []
    not_cited: list[CitedRef] = []
    for b, entry in enumerate(bib):
        if b in match:
            printed = pdf[match[b]]
            update = {"location": printed.location, "pdf_raw": printed.raw}
            to_verify.append(entry.model_copy(update=update))
        else:
            not_cited.append(entry)
    to_verify.extend(p for i, p in enumerate(pdf) if i not in paired)
    return to_verify, not_cited


# --- per-reference state -----------------------------------------------------


@dataclass
class _Candidate:
    record: SourceRecord
    level: TitleLevel
    from_id: bool


@dataclass
class _Work:
    index: int
    ref: CitedRef
    id_keys: list[str]
    candidates: list[_Candidate] = field(default_factory=list)
    # ID key -> records returned for it; keys some source answered None for;
    # keys a failed source left open; then the existence verdicts.
    id_records: dict[str, list[SourceRecord]] = field(default_factory=dict)
    id_none: set[str] = field(default_factory=set)
    id_unknown: set[str] = field(default_factory=set)
    missing: set[str] = field(default_factory=set)
    unregistered: set[str] = field(default_factory=set)
    queried: list[SourceName] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    sent: list[SentQuery] = field(default_factory=list)
    # Earlier arXiv versions of the accepted work.
    earlier: list[SourceRecord] = field(default_factory=list)
    # All names DBLP knows for each author of the work.
    name_forms: list[list[str]] = field(default_factory=list)
    # The cited link of a web-page reference nothing was found for, opened.
    link_url: str = ""
    link: LinkCheck | None = None

    @property
    def ids(self) -> set[str]:
        return {x.casefold() for x in (self.ref.doi, self.ref.arxiv_id) if x}

    def add(self, record: SourceRecord, *, from_id: bool) -> None:
        level, _ = compare_title(
            self.ref.title, record.title, cited_from_pdf=self.ref.origin == "pdf"
        )
        self.candidates.append(_Candidate(record, level, from_id))

    def took(
        self, name: SourceName, sent: list[SentQuery], *, answered: bool = False
    ) -> None:
        """Record what this reference sent to a source.

        The source counts as queried if a request went out for this reference
        or it answered for it (possibly from its cache, which sends nothing).
        """
        self.sent.extend(sent)
        if (sent or answered) and name not in self.queried:
            self.queried.append(name)

    def fail(self, name: SourceName, error: SourceError) -> None:
        self.errors[name] = f"{error.kind}: {error}"


def _call[T](
    source: Source, tripped: dict[SourceName, SourceError], call: Callable[[], T]
) -> T | SourceError:
    """One source call behind the per-run circuit breaker.

    A tripped source sends no more requests: one with a ``cache_only`` mode (as
    on `HttpSource`) still answers from its cache, others are not called; both
    answer a miss with the error that tripped them. Each source runs in a
    single thread at a time, so its trip point is ordered.
    """
    down = tripped.get(source.name)
    cache_only = getattr(source, "cache_only", None)
    if down is not None and cache_only is None:
        return down
    try:
        with cache_only(down) if down is not None else contextlib.nullcontext():
            return call()
    except SourceError as exc:
        if down is None and exc.kind in _TRIP_KINDS:
            tripped[source.name] = exc
        return exc


@dataclass
class _TitleAnswer:
    index: int
    records: list[SourceRecord]
    error: SourceError | None
    sent: list[SentQuery]
    answered: bool


def _source_rank(name: SourceName) -> int:
    return _SOURCE_ORDER.index(name)


def _norm_doi(doi: str) -> str:
    return doi.strip().casefold()


def _norm_arxiv(arxiv_id: str) -> str:
    return _ARXIV_VERSION_RE.sub("", arxiv_id.strip().casefold())


def _same_work(a: SourceRecord, b: SourceRecord) -> bool:
    """Shared DOI or arXiv ID, or titles at L0-L1 with author overlap >= 0.5."""
    if a.doi and b.doi and _norm_doi(a.doi) == _norm_doi(b.doi):
        return True
    if a.arxiv_id and b.arxiv_id and _norm_arxiv(a.arxiv_id) == _norm_arxiv(b.arxiv_id):
        return True
    return (
        compare_title(a.title, b.title)[0] in _SAME_TITLE
        and author_overlap(a.authors, b.authors) >= 0.5
    )


def _confirmed_by_authors_year(ref: CitedRef, record: SourceRecord) -> bool:
    return (
        ref.year is not None
        and record.year is not None
        and abs(ref.year - record.year) <= 1
        and author_overlap(ref.authors, record.authors) >= 0.5
    )


def _shares_most_title_words(ref: CitedRef, record: SourceRecord) -> bool:
    """The titles share at least half of the content words of the longer one,
    so a short citation ("Flux.1") does not take a paper of the same team
    with a longer title ("FLUX.1 Kontext: Flow Matching for ...")."""
    cited = set(title_tokens(ref.title, from_pdf=ref.origin == "pdf")) - STOPWORDS
    found = set(title_tokens(record.title)) - STOPWORDS
    return 2 * len(cited & found) >= max(len(cited), len(found))


def _cites_work(ref: CitedRef, cand: _Candidate) -> bool:
    """Title at L0-L1 and at least half of the cited authors: the cited work."""
    return (
        cand.level in _SAME_TITLE
        and author_overlap(ref.authors, cand.record.authors) >= 0.5
    )


def _no_cited_author(ref: CitedRef, record: SourceRecord) -> bool:
    return (
        bool(ref.authors)
        and bool(record.authors)
        and author_overlap(ref.authors, record.authors) == 0
    )


def _other_paper(ref: CitedRef, record: SourceRecord) -> bool:
    """The year far off and none of the cited authors, or no authors at all:
    another paper that shares the title, or a reprint (a 2009 book chapter of
    Shannon's 1948 article) that cannot confirm the citation."""
    return (
        ref.year is not None
        and record.year is not None
        and abs(ref.year - record.year) > _FAR_YEARS
        and (not record.authors or _no_cited_author(ref, record))
    )


def _accepted(work: _Work) -> list[_Candidate]:
    """Candidates accepted as the cited work."""

    def title_found(c: _Candidate) -> bool:
        return (
            not c.from_id
            and c.level is not TitleLevel.L5
            and not _other_paper(work.ref, c.record)
        )

    title_hit = any(title_found(c) for c in work.candidates)
    return [
        c
        for c in work.candidates
        if title_found(c)
        or (c.from_id and (c.level is not TitleLevel.L5 or not title_hit))
        or (
            _confirmed_by_authors_year(work.ref, c.record)
            and (c.from_id or _shares_most_title_words(work.ref, c.record))
        )
    ]


# --- phases ------------------------------------------------------------------


def _id_phase(
    works: list[_Work], sources: list[Source], tripped: dict[SourceName, SourceError]
) -> None:
    dois = list(dict.fromkeys(w.ref.doi for w in works if w.ref.doi))
    arxiv_ids = list(dict.fromkeys(w.ref.arxiv_id for w in works if w.ref.arxiv_id))
    if not sources or (not dois and not arxiv_ids):
        return
    ids_by_type = {
        "doi": {d.casefold() for d in dois},
        "arxiv": {a.casefold() for a in arxiv_ids},
    }

    def run(
        source: Source,
    ) -> tuple[dict[str, SourceRecord | None] | SourceError, list[SentQuery]]:
        before = len(source.sent)
        answer = _call(source, tripped, partial(source.by_ids, dois, arxiv_ids))
        return answer, [q for q in source.sent[before:] if q.kind == "id"]

    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        futures = [pool.submit(run, s) for s in sources]
        answers = [f.result() for f in futures]

    for source, (answer, sent) in zip(sources, answers, strict=True):
        failed_types = (
            _types_sent(sent, ids_by_type) if isinstance(answer, SourceError) else set()
        )
        for work in works:
            if not work.id_keys:
                continue
            answered = not isinstance(answer, SourceError) and any(
                k in answer for k in work.id_keys
            )
            work.took(
                source.name,
                [q for q in sent if _query_id(q.query) & work.ids],
                answered=answered,
            )
            if isinstance(answer, SourceError):
                charged = [
                    k for k in work.id_keys if k.split(":", 1)[0] in failed_types
                ]
                if charged:
                    work.fail(source.name, answer)
                    work.id_unknown.update(charged)
                continue
            for key in work.id_keys:
                if key not in answer:
                    continue
                record = answer[key]
                if record is None:
                    work.id_none.add(key)
                else:
                    work.id_records.setdefault(key, []).append(record)
                    work.add(record, from_id=True)


def _types_sent(sent: list[SentQuery], ids_by_type: dict[str, set[str]]) -> set[str]:
    """ID types a failed ``by_ids`` call was sent; every type if it sent nothing."""
    types = {
        kind
        for kind, ids in ids_by_type.items()
        if any(_query_id(q.query) & ids for q in sent)
    }
    return types or set(ids_by_type)


def _doi_prefix(key: str) -> str:
    return key.removeprefix("doi:").split("/", 1)[0].casefold()


def _existence_phase(
    works: list[_Work], sources: list[Source], tripped: dict[SourceName, SourceError]
) -> None:
    """Settle IDs that every source handling them answered None for.

    An arXiv ID is then missing. A DOI is missing only when Crossref confirms it
    registers the DOI's prefix: DataCite DOIs (e.g. Zenodo) are unknown to
    Crossref and usually to Semantic Scholar too.
    """
    pending: dict[str, list[tuple[_Work, str]]] = {}
    for work in works:
        for key in work.id_keys:
            if (
                key not in work.id_none
                or key in work.id_records
                or key in work.id_unknown
            ):
                continue
            if key.startswith("arxiv:"):
                work.missing.add(key)
            else:
                pending.setdefault(_doi_prefix(key), []).append((work, key))
    crossref = next((s for s in sources if s.name == "crossref"), None)
    check: Callable[[str], bool] | None = getattr(crossref, "prefix_registered", None)
    if crossref is None or check is None:
        return  # Nothing can tell missing from unregistered: "could not be checked".
    for prefix, items in pending.items():
        before = len(crossref.sent)
        answer = _call(crossref, tripped, partial(check, prefix))
        sent = crossref.sent[before:]
        for work, key in items:
            work.took("crossref", sent, answered=not isinstance(answer, SourceError))
            if isinstance(answer, SourceError):
                work.fail("crossref", answer)  # the ID stays "could not be checked"
            else:
                (work.missing if answer else work.unregistered).add(key)


def _query_id(query: str) -> set[str]:
    """The ID a sent query carries, bare and without a ``DOI:``-style prefix."""
    query = query.casefold()
    return {query, query.split(":", 1)[-1]}


def _prefetch(
    source: Source, works: list[_Work], tripped: dict[SourceName, SourceError]
) -> list[SentQuery]:
    """Batch the title searches of ``works`` on a source that can (arXiv), so
    `by_title` answers them without a request each; returns what was sent.

    A failed batch leaves its titles to single searches, which then meet the
    source's circuit breaker as before.
    """
    prefetch: Callable[[list[str]], None] | None = getattr(
        source, "prefetch_titles", None
    )
    if prefetch is None or not works:
        return []
    titles = [t for w in works for t in (w.ref.title, *_alternative_titles(w.ref))]
    before = len(source.sent)
    _call(source, tripped, partial(prefetch, titles))
    return source.sent[before:]


def _title_job(
    source: Source, works: list[_Work], tripped: dict[SourceName, SourceError]
) -> list[_TitleAnswer]:
    batched = _prefetch(source, works, tripped)
    answers: list[_TitleAnswer] = []
    for work in works:
        before = len(source.sent)
        error: SourceError | None = None
        records: list[SourceRecord] = []
        answer = _call(source, tripped, partial(source.by_title, work.ref.title))
        answered = not isinstance(answer, SourceError)
        if isinstance(answer, SourceError):
            error = answer
        else:
            records = answer
        if source.name == "dblp" and error is None:
            surname = parse_name(work.ref.authors[0]).last if work.ref.authors else ""
            if surname and _ambiguous(work, records):
                narrowed = _call(
                    source, tripped, partial(source.by_title, work.ref.title, surname)
                )
                if isinstance(narrowed, SourceError):
                    error = narrowed
                elif _title_hits(work, narrowed):
                    records = narrowed
        for alternative in _alternative_titles(work.ref):
            if error is not None or _title_hits(work, records):
                break
            retry = _call(source, tripped, partial(source.by_title, alternative))
            if isinstance(retry, SourceError):
                error = retry
            else:
                records = records + retry
        titles = {work.ref.title, *_alternative_titles(work.ref)}
        sent = [q for q in batched if q.query in titles] + source.sent[before:]
        answers.append(_TitleAnswer(work.index, records, error, sent, answered))
    return answers


def _title_hits(work: _Work, records: list[SourceRecord]) -> list[SourceRecord]:
    from_pdf = work.ref.origin == "pdf"
    return [
        r
        for r in records
        if compare_title(work.ref.title, r.title, cited_from_pdf=from_pdf)[0]
        is not TitleLevel.L5
    ]


def _ambiguous(work: _Work, records: list[SourceRecord]) -> bool:
    """At least two candidates at L0-L4 that are not the same work."""
    hits = _title_hits(work, records)
    return len(hits) >= 2 and any(not _same_work(hits[0], h) for h in hits[1:])


def _title_phase(
    works: list[_Work],
    sources: list[Source],
    names: frozenset[SourceName],
    tripped: dict[SourceName, SourceError],
) -> None:
    phase = sorted(
        (s for s in sources if s.name in names), key=lambda s: _source_rank(s.name)
    )
    if not works or not phase:
        return
    with ThreadPoolExecutor(max_workers=len(phase)) as pool:
        futures = [pool.submit(_title_job, s, works, tripped) for s in phase]
        results = [f.result() for f in futures]
    by_index = {w.index: w for w in works}
    for source, answers in zip(phase, results, strict=True):
        for answer in answers:
            work = by_index[answer.index]
            work.took(source.name, answer.sent, answered=answer.answered)
            if answer.error is not None:
                work.fail(source.name, answer.error)
            for record in answer.records:
                work.add(record, from_id=False)


# --- results -----------------------------------------------------------------


def _id_diff(
    work: _Work,
    name: Literal["doi", "arxiv_id"],
    key: str,
    versions: list[SourceRecord],
) -> FieldDiff:
    """Match if the ID resolves to the accepted work; major if missing or not it."""
    value = getattr(work.ref, name)
    records = work.id_records.get(key, [])
    if records:
        if versions and any(
            r in versions or _same_work(versions[0], r) for r in records
        ):
            return FieldDiff(
                field=name, status=DiffStatus.match, cited=value, found=value
            )
        title = records[0].title
        return FieldDiff(
            field=name,
            status=DiffStatus.major,
            cited=value,
            found=title,
            note=f"resolves to a different work: '{title}'",
        )
    if key in work.missing:
        return FieldDiff(
            field=name, status=DiffStatus.major, cited=value, note="does not exist"
        )
    if key in work.unregistered:
        return FieldDiff(
            field=name, status=DiffStatus.unchecked, cited=value, note=_UNREGISTERED
        )
    return FieldDiff(
        field=name,
        status=DiffStatus.unchecked,
        cited=value,
        note="could not be checked",
    )


def _id_diffs(work: _Work, versions: list[SourceRecord]) -> list[FieldDiff]:
    ref = work.ref
    out: list[FieldDiff] = []
    if ref.doi:
        out.append(_id_diff(work, "doi", f"doi:{ref.doi}", versions))
    if ref.arxiv_id:
        out.append(_id_diff(work, "arxiv_id", f"arxiv:{ref.arxiv_id}", versions))
    return out


def _closest(work: _Work, rejected: list[_Candidate]) -> SourceRecord | None:
    cited = set(title_tokens(work.ref.title, from_pdf=work.ref.origin == "pdf"))
    best: SourceRecord | None = None
    best_shared = 0
    for cand in rejected:
        shared = len(cited & set(title_tokens(cand.record.title)))
        if shared > best_shared:
            best, best_shared = cand.record, shared
    return best


def _versions(
    work: _Work, best: _Candidate, accepted: list[_Candidate]
) -> list[SourceRecord]:
    """The best record plus accepted records of the same work.

    A record joins when it is the same work as the best record, or when its
    title and authors match the citation (the best record may list wrong
    authors). An ID record also joins when its identity is confirmed beyond
    its ID alone (title at L0-L4, or authors and year): the cited ID ties it
    to the work.
    """
    versions = [best.record]
    for cand in accepted:
        rec = cand.record
        confirmed_id = cand.from_id and (
            cand.level is not TitleLevel.L5 or _confirmed_by_authors_year(work.ref, rec)
        )
        if cand is best or not (
            confirmed_id or _same_work(best.record, rec) or _cites_work(work.ref, cand)
        ):
            continue
        if any(
            v == rec
            or (
                rec.identifier
                and v.source == rec.source
                and v.identifier == rec.identifier
            )
            for v in versions
        ):
            continue
        versions.append(rec)
    return versions


def _result(work: _Work) -> ReferenceResult:
    ref = work.ref
    accepted = _accepted(work)
    common = {
        "ref": ref,
        "sources_queried": work.queried,
        "source_errors": work.errors,
        "sent": work.sent,
    }
    if not accepted:
        rejected = work.candidates
        answered = {s for s in work.queried if s not in work.errors}
        status = (
            RefStatus.NOT_FOUND
            if _REQUIRED_FOR_NOT_FOUND <= answered
            else RefStatus.UNVERIFIABLE
        )
        note = ""
        link: LinkVerdict | None = None
        if reason := non_paper_reason(ref):
            status, note, link = _web_verdict(work, reason, status)
        return ReferenceResult(
            status=status,
            link=link,
            diffs=_id_diffs(work, []),
            closest=_closest(work, rejected),
            note=note,
            **common,
        )
    order = {id(c): i for i, c in enumerate(work.candidates)}
    # Best title level; among equal titles (different papers can share one),
    # the record whose authors and year agree with the citation, then one with
    # any cited author, then source order.
    best = min(
        accepted,
        key=lambda c: (
            _RANK[c.level],
            not _confirmed_by_authors_year(ref, c.record),
            _no_cited_author(ref, c.record),
            _source_rank(c.record.source),
            order[id(c)],
        ),
    )
    versions = [*_versions(work, best, accepted), *work.earlier]
    from_pdf = ref.origin == "pdf"
    title_level, title_diff = min(
        (compare_title(ref.title, v.title, cited_from_pdf=from_pdf) for v in versions),
        key=lambda t: _RANK[t[0]],
    )
    with_authors = [v for v in versions if v.authors]
    if with_authors:
        author_diff = min(
            (
                compare_authors(
                    ref.authors,
                    ref.authors_truncated,
                    ref.truncated_count,
                    v.authors,
                    name_forms=work.name_forms,
                )
                for v in with_authors
            ),
            key=lambda d: SEVERITY[d.status],
        )
    else:
        author_diff = compare_authors(
            ref.authors, ref.authors_truncated, ref.truncated_count, []
        )
    diffs = [
        title_diff,
        author_diff,
        compare_year(
            ref.year,
            ref.venue,
            versions,
            title_authors_match=title_diff.status is DiffStatus.match
            and author_diff.status is DiffStatus.match,
        ),
        compare_venue(ref.venue, versions),
        *_id_diffs(work, versions),
    ]
    worst = max(SEVERITY[d.status] for d in diffs)
    status = (
        RefStatus.PARTIAL_MAJOR
        if worst == SEVERITY[DiffStatus.major]
        else RefStatus.PARTIAL_MINOR
        if worst == SEVERITY[DiffStatus.minor]
        else RefStatus.MATCH
    )
    return ReferenceResult(
        status=status,
        diffs=diffs,
        versions=versions,
        title_level=title_level,
        **common,
    )


# Fields another record of the same work may show as cited.
_RECHECKED = frozenset({"title", "authors", "year"})
# Fields an earlier arXiv version may show as cited.
_REVISED = frozenset({"title", "authors"})


def _major_in(result: ReferenceResult, fields: frozenset[str]) -> bool:
    return any(d.field in fields and d.status is DiffStatus.major for d in result.diffs)


def _needs_fallback(work: _Work) -> bool:
    """No accepted record, or a major title, author or year difference."""
    return not _accepted(work) or _major_in(_result(work), _RECHECKED)


def _retitled_phase(
    works: list[_Work], sources: list[Source], tripped: dict[SourceName, SourceError]
) -> None:
    """Find arXiv papers retitled after the version the citation copies.

    For references with no accepted record, arXiv is searched by the first
    author's surname and the title's longest words; for papers by at least
    half of the cited authors, the earlier versions are fetched. An earlier
    version whose title matches the citation (L0-L4) becomes a candidate, and
    the current version joins the result's versions.
    """
    arxiv = next((s for s in sources if s.name == "arxiv"), None)
    search: Callable[[str, str], list[SourceRecord]] | None = getattr(
        arxiv, "by_author_words", None
    )
    fetch: Callable[[list[str]], dict[str, list[SourceRecord]]] | None = getattr(
        arxiv, "older_versions", None
    )
    if arxiv is None or search is None or fetch is None:
        return
    found: dict[int, list[SourceRecord]] = {}
    for work in works:
        if not work.ref.authors:
            continue
        surname = parse_name(work.ref.authors[0]).last
        before = len(arxiv.sent)
        answer = _call(arxiv, tripped, partial(search, work.ref.title, surname))
        work.took(
            "arxiv", arxiv.sent[before:], answered=not isinstance(answer, SourceError)
        )
        if isinstance(answer, SourceError):
            work.fail("arxiv", answer)
            continue
        papers = [
            r
            for r in answer
            if r.arxiv_id and author_overlap(work.ref.authors, r.authors) >= 0.5
        ]
        if papers:
            found[work.index] = papers
    if not found:
        return
    ids = sorted({_norm_arxiv(r.arxiv_id) for papers in found.values() for r in papers})
    before = len(arxiv.sent)
    answer = _call(arxiv, tripped, partial(fetch, ids))
    sent = arxiv.sent[before:]
    for work in works:
        papers = found.get(work.index)
        if papers is None:
            continue
        mine = {_norm_arxiv(r.arxiv_id) for r in papers}
        work.took(
            "arxiv",
            [q for q in sent if _norm_arxiv(q.query) in mine],
            answered=not isinstance(answer, SourceError),
        )
        if isinstance(answer, SourceError):
            work.fail("arxiv", answer)
            continue
        from_pdf = work.ref.origin == "pdf"
        for current in papers:
            earlier = answer.get(_norm_arxiv(current.arxiv_id), [])
            hits = [
                r
                for r in earlier
                if compare_title(work.ref.title, r.title, cited_from_pdf=from_pdf)[0]
                is not TitleLevel.L5
            ]
            for record in hits:
                work.add(record, from_id=False)
            if hits:
                work.earlier.append(current)


def _earlier_phase(
    works: list[_Work], sources: list[Source], tripped: dict[SourceName, SourceError]
) -> None:
    """Fetch earlier arXiv versions for references whose title or authors still
    differ majorly from the accepted records and whose versions carry an arXiv ID.
    """
    arxiv = next((s for s in sources if s.name == "arxiv"), None)
    fetch: Callable[[list[str]], dict[str, list[SourceRecord]]] | None = getattr(
        arxiv, "older_versions", None
    )
    if arxiv is None or fetch is None:
        return
    asked: dict[int, set[str]] = {}
    for work in works:
        result = _result(work)
        if not _major_in(result, _REVISED):
            continue
        if ids := {_norm_arxiv(v.arxiv_id) for v in result.versions if v.arxiv_id}:
            asked[work.index] = ids
    if not asked:
        return
    before = len(arxiv.sent)
    answer = _call(arxiv, tripped, partial(fetch, sorted(set().union(*asked.values()))))
    sent = arxiv.sent[before:]
    for work in works:
        ids = asked.get(work.index)
        if ids is None:
            continue
        work.took(
            "arxiv",
            [q for q in sent if _norm_arxiv(q.query) in ids],
            answered=not isinstance(answer, SourceError),
        )
        if isinstance(answer, SourceError):
            work.fail("arxiv", answer)
            continue
        for key, records in answer.items():
            if _norm_arxiv(key) in ids:
                work.earlier.extend(records)


# Author diff items that another name of the same person may explain.
_OTHER_NAME = frozenset({DiffKind.not_in_record, DiffKind.spelling})


def _name_forms_title(versions: list[SourceRecord]) -> str:
    """A DBLP record's title (DBLP's own spelling), else the best record's."""
    return next((v.title for v in versions if v.source == "dblp"), versions[0].title)


def _name_forms_phase(works: list[_Work], sources: list[Source]) -> None:
    """Ask DBLP, once per reference, for all name forms of the work's authors
    when cited authors are still not in the records or spelled differently.

    DBLP's SPARQL endpoint is a service apart from its search API, so it has a
    circuit breaker of its own: a bot check on search does not stop it. A
    failure keeps the comparison as it was.
    """
    dblp = next((s for s in sources if s.name == "dblp"), None)
    fetch: Callable[[str], list[list[str]]] | None = getattr(dblp, "name_forms", None)
    if dblp is None or fetch is None:
        return
    tripped: dict[SourceName, SourceError] = {}
    for work in works:
        result = _result(work)
        authors = next((d for d in result.diffs if d.field == "authors"), None)
        if authors is None or not any(i.kind in _OTHER_NAME for i in authors.items):
            continue
        before = len(dblp.sent)
        title = _name_forms_title(result.versions)
        answer = _call(dblp, tripped, partial(fetch, title))
        work.took(
            "dblp", dblp.sent[before:], answered=not isinstance(answer, SourceError)
        )
        if isinstance(answer, SourceError):
            # An earlier DBLP search error stays the one reported.
            if "dblp" not in work.errors:
                work.fail("dblp", answer)
            continue
        work.name_forms = answer


def _web_verdict(
    work: _Work, reason: str, status: RefStatus
) -> tuple[RefStatus, str, LinkVerdict | None]:
    """Status, note and link verdict of an unfound web-page reference, after
    its link check: a dead link or a page not mentioning the title means it
    does not exist. A link that could not be checked, or was not opened, is
    "unchecked": the report asks the reader to open it.

    Without a link to open, the signals alone excuse nothing: ``status`` (the
    lookup's NOT_FOUND or UNVERIFIABLE) stands."""
    link, url = work.link, work.link_url
    if link is not None and link.verdict == "dead":
        return RefStatus.NOT_FOUND, f"Its link {url} is dead ({link.reason}).", "dead"
    if link is not None and link.verdict == "unrelated":
        return RefStatus.NOT_FOUND, (
            f"Its link {url} shows a page that does not mention the cited title"
            f" ({link.reason})."
        ), "unrelated"
    if cited_link(work.ref) is None:
        if status is not RefStatus.NOT_FOUND:
            return status, "", None
        note = f"The entry {reason}: web-page signals but no link to open."
        return status, note, None
    if url and reason.startswith("links to "):
        reason = f"links to {url}"  # the reading of a broken link that was opened
    note = f"not a paper: the entry {reason}"
    if link is None:
        return RefStatus.NOT_A_PAPER, f"{note}; the link was not opened", "unchecked"
    if link.verdict == "mentions_title":
        return RefStatus.NOT_A_PAPER, f"{note}; the page mentions the title", "mentions_title"
    note += f"; the link could not be checked ({link.reason})"
    return RefStatus.NOT_A_PAPER, note, "unchecked"


_LINK_RANK = {"dead": 0, "unrelated": 1, "unchecked": 2, "mentions_title": 3}


def _link_phase(works: list[_Work], links: Links) -> None:
    """Open the cited link of each unfound web-page reference, one thread per
    host so each host sees its requests one at a time."""
    by_host: dict[str, list[tuple[_Work, list[str]]]] = {}
    for work in works:
        if _accepted(work) or non_paper_reason(work.ref) is None:
            continue
        urls = [u if "://" in u else f"https://{u}" for u in cited_links(work.ref)]
        if urls:
            host = (urlsplit(urls[0]).hostname or "").casefold()
            by_host.setdefault(host, []).append((work, urls))

    def run(items: list[tuple[_Work, list[str]]]) -> None:
        # A link LaTeX broke with a space reads two ways: the other reading
        # is opened when the first shows nothing, and the better one counts.
        for work, urls in items:
            for url in urls:
                link = links.check(url, work.ref.title)
                work.sent.extend(link.sent)
                if work.link is None or _LINK_RANK[link.verdict] > _LINK_RANK[work.link.verdict]:
                    work.link_url, work.link = url, link
                if link.verdict not in ("dead", "unrelated"):
                    break

    if by_host:
        with ThreadPoolExecutor(max_workers=min(8, len(by_host))) as pool:
            list(pool.map(run, by_host.values()))


# --- entry point -------------------------------------------------------------


def verify_references(
    refs: list[CitedRef],
    sources: Sequence[Source],
    *,
    links: Links | None = None,
    log: Callable[[str], None] | None = None,
) -> VerifyOutcome:
    """Look up each reference and compare its fields; results keep ``refs`` order.

    ``links``, when given, opens the cited link of each web-page reference
    nothing was found for (see `arrcheck.refs.links`)."""
    sources = list(sources)
    start = [(s.requests, len(s.sent)) for s in sources]
    links_start = (links.requests, len(links.sent)) if links is not None else (0, 0)
    works = [
        _Work(
            index=i,
            ref=r,
            id_keys=[
                *([f"doi:{r.doi}"] if r.doi else []),
                *([f"arxiv:{r.arxiv_id}"] if r.arxiv_id else []),
            ],
        )
        for i, r in enumerate(refs)
        if title_tokens(r.title)
    ]
    if log is not None:
        n = len(works)
        k_ids = sum(1 for w in works if w.id_keys)
        log(
            f"Checking {n} references: {k_ids} by DOI/arXiv ID, {n - k_ids} by title"
            " (Semantic Scholar, DBLP; Crossref and arXiv as fallback)."
        )

    tripped: dict[SourceName, SourceError] = {}
    _id_phase(works, sources, tripped)
    _existence_phase(works, sources, tripped)
    _title_phase(
        [
            w
            for w in works
            if not any(c.from_id and c.level is not TitleLevel.L5 for c in w.candidates)
        ],
        sources,
        _PRIMARY,
        tripped,
    )
    _title_phase([w for w in works if _needs_fallback(w)], sources, _FALLBACK, tripped)
    _retitled_phase(
        [w for w in works if not _accepted(w) and non_paper_reason(w.ref) is None],
        sources,
        tripped,
    )
    _earlier_phase(works, sources, tripped)
    _name_forms_phase(works, sources)
    if links is not None:
        _link_phase(works, links)

    results: list[ReferenceResult | None] = [None] * len(refs)
    for work in works:
        results[work.index] = _result(work)
    final = [
        r
        if r is not None
        else ReferenceResult(ref=ref, status=RefStatus.UNVERIFIABLE, note="no title")
        for ref, r in zip(refs, results, strict=True)
    ]
    sent: list[SentQuery] = []
    for source, (_, n_sent) in zip(sources, start, strict=True):
        sent.extend(source.sent[n_sent:])
    requests = sum(
        s.requests - n_req for s, (n_req, _) in zip(sources, start, strict=True)
    )
    if links is not None:
        sent.extend(links.sent[links_start[1] :])
        requests += links.requests - links_start[0]
    return VerifyOutcome(results=final, requests=requests, sent=sent)
