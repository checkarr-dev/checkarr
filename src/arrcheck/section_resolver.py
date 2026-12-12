"""Resolve a checklist item's section pointers against a parsed manuscript.

The checklist parser turns an author's pointer into normalized refs (``4.2``,
``A``, ``table-2``, ``limitations``, ``appendix``). A ref rarely has to equal a
manuscript section id: "the Limitations section" may be numbered ``7`` in the
paper, a figure is a caption span, and "Appendix" names no single section.
:func:`resolve_pointer` maps each ref to what it denotes and says how:

* ``exact_id``        the section with that id, plus its subsections
* ``title``           the one section whose title is the cited name
* ``inline_heading``  paragraph(s) opening with the name as a run-in heading
* ``caption``         a table/figure caption span and the section holding it
* ``appendix``        a bare "Appendix": the one appendix root, or every root
                      as a candidate when the paper has several
* ``ambiguous``       several sections bear the cited name: candidates only
* ``unresolved``      nothing in the manuscript carries the id or the name

Matching is by identity of ids and names only. A pointer that fits nothing
stays unresolved with its raw text; no nearest section is ever substituted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from arrcheck.checklist_parser import SectionRef, _flatten, find_section_refs
from arrcheck.schemas import ParsedManuscript, Section, StrictModel

_Key = tuple[str, ...]

_WORD = re.compile(r"[^\W_]+")
_NUMBERED_ID = re.compile(r"(?:\d+|[A-Z])(?:\.\d+)*")
_APPENDIX_ROOT_ID = re.compile(r"[A-Z]")
_FLOAT_REF = re.compile(r"(table|figure)-(.+)")
_FLOAT_WORDS = {"table": r"tables?|tabs?\.", "figure": r"figures?|figs?\."}
# "Limitations. We only ..." / "Ethics: all annotators ...".
_RUN_IN_HEADING = re.compile(r"\s*([^.:\n]{2,80})[.:](?=\s|$)")
# The title an author writes after a number: "9 Ethics", "3.5 (Data Annotation)".
_NAMED_TITLE = re.compile(
    r"\s*[:–—-]?\s*(?:\(([^()\n]{2,100})\)|[\"“'‘]([^\"”'’\n]{2,100})[\"”'’]|([^,;.()\n]{2,100}))"
)
_APPENDIX_REF = "appendix"
_APPENDIX_TITLES = frozenset({("appendix",), ("appendice",), ("supplementary", "material")})
_REFERENCE_TITLES = frozenset({("reference",), ("bibliography",)})


class RefOutcome(StrEnum):
    EXACT_ID = "exact_id"
    TITLE = "title"
    INLINE_HEADING = "inline_heading"
    CAPTION = "caption"
    APPENDIX = "appendix"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED = "unresolved"


class ResolutionStatus(StrEnum):
    """``partial`` covers any mix: some refs unresolved, or some with candidates only."""

    ALL_RESOLVED = "all_resolved"
    PARTIAL = "partial"
    NONE = "none"
    NO_POINTER = "no_pointer"


class RefResolution(StrictModel):
    """What one normalized ref denotes in the manuscript.

    ``section_ids`` and ``span_ids`` are definite targets; a ref with only
    ``candidate_section_ids`` is one of several sections, undecided.
    """

    ref: str
    raw: str
    outcome: RefOutcome
    section_ids: list[str]
    span_ids: list[str]
    candidate_section_ids: list[str]
    note: str

    @property
    def resolved(self) -> bool:
        return bool(self.section_ids or self.span_ids)


class Resolution(StrictModel):
    """All of an item's pointers, with the union of their targets in document order."""

    status: ResolutionStatus
    refs: list[RefResolution]
    section_ids: list[str]
    span_ids: list[str]
    candidate_section_ids: list[str]
    unresolved: list[RefResolution]


def _key(text: str) -> _Key:
    """A title's words, lowercased and plural-insensitive: 'Limitation' == 'Limitations'."""
    words = []
    for word in _WORD.findall(text.casefold()):
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append("acknowledgment" if word == "acknowledgement" else word)
    return tuple(words)


def _contains(title: _Key, name: _Key) -> bool:
    return any(title[i : i + len(name)] == name for i in range(len(title) - len(name) + 1))


@dataclass(frozen=True, slots=True)
class _Target:
    outcome: RefOutcome
    note: str
    section_ids: tuple[str, ...] = ()
    span_ids: tuple[str, ...] = ()
    candidate_section_ids: tuple[str, ...] = ()


class _Index:
    def __init__(self, ms: ParsedManuscript) -> None:
        self.sections: list[Section] = ms.sections
        self.order = {section.section_id: i for i, section in enumerate(ms.sections)}
        self.title_keys = {section.section_id: _key(section.title) for section in ms.sections}
        self.spans = sorted(ms.spans, key=lambda span: span.reading_order)

    def family(self, section_id: str) -> tuple[str, ...]:
        """The section and its subsections: "4" covers "4.1" and "4.1.2", never "40"."""
        prefix = section_id + "."
        return tuple(s for s in self.order if s == section_id or s.startswith(prefix))

    def families(self, section_ids: list[str]) -> tuple[str, ...]:
        wanted = {member for section_id in section_ids for member in self.family(section_id)}
        return tuple(s for s in self.order if s in wanted)

    def by_name(self, name: str, *, substring: bool) -> _Target | None:
        """Sections titled ``name``, else paragraphs headed by it, else titles containing it."""
        key = _key(name)
        if not key:
            return None
        if target := self._titled(
            name, [s for s, title in self.title_keys.items() if title == key]
        ):
            return target
        headed = tuple(
            span.span_id
            for span in self.spans
            if (match := _RUN_IN_HEADING.match(span.text)) and _key(match[1]) == key
        )
        if headed:
            note = f"run-in heading {name!r} in {', '.join(headed)}"
            return _Target(RefOutcome.INLINE_HEADING, note, span_ids=headed)
        if substring:
            return self._titled(
                name, [s for s, title in self.title_keys.items() if _contains(title, key)]
            )
        return None

    def _titled(self, name: str, matches: list[str]) -> _Target | None:
        if not matches:
            return None
        if len(matches) == 1:
            title = self.sections[self.order[matches[0]]].title
            note = f"{name!r} is the title of section {matches[0]} ({title!r})"
            return _Target(RefOutcome.TITLE, note, section_ids=self.family(matches[0]))
        note = f"{len(matches)} sections are titled {name!r}: {', '.join(matches)}"
        return _Target(RefOutcome.AMBIGUOUS, note, candidate_section_ids=self.families(matches))

    def numbered(self, ref: str, named_titles: list[str]) -> _Target | None:
        if family := self.family(ref):
            return _Target(RefOutcome.EXACT_ID, f"section id {ref}", section_ids=family)
        # The number is not in the paper (renumbered, or the heading is unnumbered
        # there), but the author also wrote the section's name next to it.
        for title in named_titles:
            if target := self.by_name(title, substring=False):
                note = f"no section {ref}; {target.note}"
                return _Target(
                    target.outcome,
                    note,
                    target.section_ids,
                    target.span_ids,
                    target.candidate_section_ids,
                )
        return None

    def caption(self, kind: str, label: str) -> _Target | None:
        pattern = re.compile(
            rf"\s*(?:{_FLOAT_WORDS[kind]})\s*{re.escape(label)}(?:\s*:|\.(?!\d))", re.IGNORECASE
        )
        captions = [span for span in self.spans if pattern.match(span.text)]
        if not captions:
            return None
        holders = self.ordered({span.section_id for span in captions})
        span_ids = tuple(span.span_id for span in captions)
        note = f"{kind} {label} caption {', '.join(span_ids)} in section {', '.join(holders)}"
        return _Target(RefOutcome.CAPTION, note, section_ids=holders, span_ids=span_ids)

    def appendix(self) -> _Target | None:
        """Appendix roots: lettered top-level sections after the references, or 'Appendix'."""
        after = max(
            (
                self.spans_end(section.section_id)
                for section in self.sections
                if self.title_keys[section.section_id] in _REFERENCE_TITLES
            ),
            default=-1,
        )
        # A lettered section is judged by where it ends: one whose text runs past
        # the references is an appendix even if a stray early heading shares its id.
        roots = [
            section.section_id
            for section in self.sections
            if self.title_keys[section.section_id] in _APPENDIX_TITLES
            or (
                _APPENDIX_ROOT_ID.fullmatch(section.section_id)
                and self.spans_end(section.section_id) > after
            )
        ]
        if not roots:
            return None
        if len(roots) == 1:
            note = f"the appendix is section {roots[0]}"
            return _Target(RefOutcome.APPENDIX, note, section_ids=self.family(roots[0]))
        note = f"{len(roots)} appendix sections: {', '.join(roots)}"
        return _Target(RefOutcome.APPENDIX, note, candidate_section_ids=self.families(roots))

    def spans_end(self, section_id: str) -> int:
        return max((s.reading_order for s in self.spans if s.section_id == section_id), default=-1)

    def ordered(self, section_ids: set[str]) -> tuple[str, ...]:
        return tuple(s for s in self.order if s in section_ids)

    def resolve(self, ref: str, named_titles: list[str]) -> _Target:
        if ref == _APPENDIX_REF:
            target = self.appendix()
        elif match := _FLOAT_REF.fullmatch(ref):
            target = self.caption(match[1], match[2])
        elif _NUMBERED_ID.fullmatch(ref):
            target = self.numbered(ref, named_titles)
        elif ref in self.order:
            target = _Target(RefOutcome.EXACT_ID, f"section id {ref}", section_ids=self.family(ref))
        else:
            target = self.by_name(ref.replace("-", " "), substring=True)
        return target or _Target(
            RefOutcome.UNRESOLVED, f"nothing in the manuscript matches {ref!r}"
        )


def _named_titles(source: str, ref: SectionRef) -> list[str]:
    """Titles written right after the last id of a pointer, most specific first."""
    piece = source[ref.start : ref.end]
    at = piece.rfind(ref.ids[-1])
    if at < 0:
        return []
    match = _NAMED_TITLE.match(piece[at + len(ref.ids[-1]) :] + source[ref.end :])
    if match is None:
        return []
    title = next(group for group in match.groups() if group is not None).strip()
    # "5 Experiments and Appendix B": the name may end where the next pointer begins.
    return list(dict.fromkeys(t for t in (title, title.split(" and ")[0].strip()) if t))


def _raw_pointers(source: str) -> dict[str, tuple[str, list[str]]]:
    """For each normalized ref: the author's text that produced it and any title it names."""
    pointers: dict[str, tuple[str, list[str]]] = {}
    for ref in find_section_refs(source):
        piece = source[ref.start : ref.end]
        for section_id in ref.ids:
            titles = _named_titles(source, ref) if section_id == ref.ids[-1] else []
            pointers.setdefault(section_id, (piece, titles))
    return pointers


def resolve_pointer(text: str | None, ms: ParsedManuscript) -> Resolution:
    """Resolve the section pointers written in free ``text`` against ``ms``."""
    source = text or ""
    return _resolve(_flatten(find_section_refs(source)), _raw_pointers(source), text, ms)


def _resolve(
    normalized: list[str],
    pointers: dict[str, tuple[str, list[str]]],
    fallback_raw: str | None,
    ms: ParsedManuscript,
) -> Resolution:
    index = _Index(ms)
    refs = []
    for ref in dict.fromkeys(normalized):
        raw, named_titles = pointers.get(ref, (fallback_raw or ref, []))
        target = index.resolve(ref, named_titles)
        refs.append(
            RefResolution(
                ref=ref,
                raw=raw,
                outcome=target.outcome,
                section_ids=list(target.section_ids),
                span_ids=list(target.span_ids),
                candidate_section_ids=list(target.candidate_section_ids),
                note=target.note,
            )
        )

    section_ids = {s for ref in refs for s in ref.section_ids}
    span_ids = {s for ref in refs for s in ref.span_ids}
    candidates = {s for ref in refs for s in ref.candidate_section_ids} - section_ids
    if not refs:
        status = ResolutionStatus.NO_POINTER
    elif all(ref.resolved for ref in refs):
        status = ResolutionStatus.ALL_RESOLVED
    elif section_ids or span_ids or candidates:
        status = ResolutionStatus.PARTIAL
    else:
        status = ResolutionStatus.NONE
    return Resolution(
        status=status,
        refs=refs,
        section_ids=list(index.ordered(section_ids)),
        span_ids=[span.span_id for span in index.spans if span.span_id in span_ids],
        candidate_section_ids=list(index.ordered(candidates)),
        unresolved=[ref for ref in refs if not ref.resolved and not ref.candidate_section_ids],
    )


def cited_span_ids(resolution: Resolution, ms: ParsedManuscript) -> list[str]:
    """Every span a resolution points at, candidates included, in reading order."""
    sections = {*resolution.section_ids, *resolution.candidate_section_ids}
    spans = set(resolution.span_ids)
    return [
        span.span_id
        for span in sorted(ms.spans, key=lambda span: span.reading_order)
        if span.section_id in sections or span.span_id in spans
    ]
