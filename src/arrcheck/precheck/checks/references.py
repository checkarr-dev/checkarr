"""Reference verification findings (results computed in `run_precheck`)."""

from __future__ import annotations

from arrcheck.precheck.checks import CheckInput, RefsInput
from arrcheck.precheck.report import Finding, Location, Severity
from arrcheck.refs.model import CitedRef, DiffStatus, ReferenceResult, RefStatus

_PROBLEMS: dict[RefStatus, tuple[str, str]] = {
    RefStatus.NOT_FOUND: ("refs.not_found", "not found"),
    RefStatus.PARTIAL_MAJOR: (
        "refs.partial_major",
        "partial match (major differences)",
    ),
    RefStatus.PARTIAL_MINOR: (
        "refs.partial_minor",
        "partial match (minor differences)",
    ),
}
# Minor differences in these fields alone are common (preprint vs proceedings)
# and stay in the references table without a CHECK finding.
_QUIET_FIELDS = frozenset({"venue", "year"})
_UNLOCATED = "not located in the PDF reference list"
# What --check-refs sends, for the CLI help and the "not checked" finding.
CHECK_REFS_SENDS = (
    "sends reference titles and DOIs/arXiv IDs to arXiv, Semantic Scholar, DBLP"
    " and Crossref; the first author's surname to DBLP for ambiguous titles and,"
    " with up to four title words, to arXiv for references not found; and opens"
    " the links of web pages, models and software not found, whose sites (and"
    " the sites they redirect to) see your IP address"
)
# What --check-refs sends in reviewer mode, where no link is opened.
CHECK_REFS_SENDS_REVIEWER = (
    "sends reference titles and DOIs/arXiv IDs to arXiv, Semantic Scholar, DBLP"
    " and Crossref, and the first author's surname to DBLP for ambiguous titles and,"
    " with up to four title words, to arXiv for references not found; links in the"
    " references are never opened"
)


def _label(ref: CitedRef) -> str:
    return f"[{ref.key.removeprefix('pdf:')}]" if ref.origin == "pdf" else ref.key


def _locations(ref: CitedRef) -> list[Location]:
    if ref.location is None:
        return []
    return [
        Location(
            page=ref.location.page, bbox=ref.location.bbox, quote=ref.raw[:80] or None
        )
    ]


def _detail(r: ReferenceResult) -> str:
    if r.status is RefStatus.NOT_FOUND:
        answered = [s for s in r.sources_queried if s not in r.source_errors]
        detail = f"Not found in {', '.join(answered)}" if answered else "Not found"
        if r.source_errors:
            failed = ", ".join(
                f"{s} failed: {e.split(':', 1)[0]}" for s, e in r.source_errors.items()
            )
            detail += f" ({failed})"
        detail += "."
        if r.closest is not None:
            c = r.closest
            where = ", ".join(str(part) for part in (c.source, c.year) if part)
            detail += f" Closest record: '{c.title}' ({where})."
        if r.note:  # why a web-page reference counts as not found
            detail += f" {r.note}"
        return detail
    return "; ".join(
        f"{d.field}: {d.note}"
        for d in r.diffs
        if d.status in (DiffStatus.minor, DiffStatus.major)
    )


def _unverifiable(r: ReferenceResult, unlocated: str | None) -> str:
    reason = r.note or "sources failed: " + ", ".join(
        f"{name} ({msg})" for name, msg in r.source_errors.items()
    )
    if r.ref.location is None and unlocated:
        reason += f" ({unlocated})"
    return f"{_label(r.ref)}: {reason}"


def _not_a_paper(r: ReferenceResult) -> str:
    reason = r.note.removeprefix("not a paper: the entry ")
    return f"{_label(r.ref)} {r.ref.title or r.ref.raw[:60]} ({reason})"


def _link_unchecked(r: ReferenceResult, unlocated: str | None) -> Finding:
    """A web-page reference whose link could not be checked: only the reader
    can tell whether the page exists, so it is a finding to check."""
    reason = r.note.removeprefix("not a paper: the entry ")
    detail = (
        f"It cites a web page, model or software, which scholarly databases do"
        f" not list, and {reason}. Open the link to check that it shows the"
        " cited work."
    )
    locations = _locations(r.ref)
    if not locations and unlocated:
        detail += f" ({unlocated})"
    return Finding(
        check_id="refs.link_unchecked",
        severity=Severity.CHECK,
        title=f"Reference {_label(r.ref)}: link could not be checked",
        detail=detail,
        locations=locations,
    )


def _link_not_opened(r: ReferenceResult, unlocated: str | None) -> Finding:
    """A web-page reference in reviewer mode, where links are deliberately not opened."""
    detail = (
        "It cites a web page, model or software, which scholarly databases do"
        " not list; it is not verified (links are not opened in reviewer mode)."
    )
    locations = _locations(r.ref)
    if not locations and unlocated:
        detail += f" ({unlocated})"
    return Finding(
        check_id="refs.link_not_opened",
        severity=Severity.NOT_CHECKED,
        title=f"Reference {_label(r.ref)}: not verified (links are not opened in reviewer mode)",
        detail=detail,
        locations=locations,
    )


def _is_problem(r: ReferenceResult) -> bool:
    if r.status is RefStatus.PARTIAL_MINOR:
        return any(
            d.field not in _QUIET_FIELDS
            for d in r.diffs
            if d.status in (DiffStatus.minor, DiffStatus.major)
        )
    return r.status in _PROBLEMS


def _problem(r: ReferenceResult, unlocated: str | None) -> Finding:
    check_id, words = _PROBLEMS[r.status]
    detail = _detail(r)
    locations = _locations(r.ref)
    if not locations and unlocated:
        detail = f"{detail} ({unlocated})" if detail else unlocated
    return Finding(
        check_id=check_id,
        severity=Severity.CHECK,
        title=f"Reference {_label(r.ref)}: {words}",
        detail=detail,
        locations=locations,
    )


_NOT_CITED_KEYS = 50


def _not_cited_detail(refs: list[CitedRef]) -> str:
    """Count plus the first `_NOT_CITED_KEYS` keys (anthology.bib holds ~10^5)."""
    keys = ", ".join(r.key for r in refs[:_NOT_CITED_KEYS])
    more = len(refs) - _NOT_CITED_KEYS
    tail = f", and {more} more" if more > 0 else ""
    return f"{len(refs)} entries absent from the PDF reference list: {keys}{tail}"


def check_references(inp: CheckInput) -> list[Finding]:
    return reference_findings(inp.references, links_opened=inp.links_opened)


def reference_findings(refs: RefsInput | None, *, links_opened: bool = True) -> list[Finding]:
    """Findings for verified references; without a PDF (``refs.from_pdf`` false) none is located.
    ``links_opened`` false (reviewer mode) describes a lookup that opens no link."""
    if refs is None:
        sends = CHECK_REFS_SENDS if links_opened else CHECK_REFS_SENDS_REVIEWER
        return [
            Finding(
                check_id="not_checked.citations",
                severity=Severity.NOT_CHECKED,
                title="Citation existence",
                detail=f"Not checked; rerun with --check-refs ({sends}).",
            )
        ]
    if refs.error is not None:
        return [
            Finding(
                check_id="error.references",
                severity=Severity.NOT_CHECKED,
                title="References not verified",
                detail=f"The reference lookup could not run: {refs.error}",
            )
        ]
    if not refs.results:
        # Every PDF entry is verified, paired or not: no results means the PDF
        # gave no reference list, and bib entries are then never looked up.
        detail = "No reference list was found in the PDF."
        if refs.not_cited:
            detail += (
                f" The {len(refs.not_cited)} .bib entries were not looked up: none can be"
                " confirmed as cited."
            )
        return [
            Finding(
                check_id="refs.unverifiable",
                severity=Severity.NOT_CHECKED,
                title="References not verified",
                detail=detail,
            )
        ]
    unlocated = _UNLOCATED if refs.from_pdf else None
    out = [_problem(r, unlocated) for r in refs.results if _is_problem(r)]
    not_papers = [r for r in refs.results if r.status is RefStatus.NOT_A_PAPER]
    unchecked = _link_unchecked if refs.links_opened else _link_not_opened
    out += [unchecked(r, unlocated) for r in not_papers if r.link == "unchecked"]
    not_papers = [r for r in not_papers if r.link != "unchecked"]
    n_match = sum(1 for r in refs.results if r.status is RefStatus.MATCH)
    if n_match:
        out.append(
            Finding(
                check_id="refs.match",
                severity=Severity.OK,
                title="References match",
                detail=f"{n_match} references match",
            )
        )
    unverifiable = [r for r in refs.results if r.status is RefStatus.UNVERIFIABLE]
    if unverifiable:
        out.append(
            Finding(
                check_id="refs.unverifiable",
                severity=Severity.NOT_CHECKED,
                title="References not verified",
                detail="; ".join(_unverifiable(r, unlocated) for r in unverifiable),
                locations=[loc for r in unverifiable for loc in _locations(r.ref)],
            )
        )
    if not_papers:
        out.append(
            Finding(
                check_id="refs.not_a_paper",
                severity=Severity.NOT_CHECKED,
                title="Web pages, models and software",
                detail=(
                    f"{len(not_papers)} references cite a web page, model or software,"
                    " which scholarly databases do not list; check each link yourself: "
                    + "; ".join(_not_a_paper(r) for r in not_papers)
                ),
                locations=[loc for r in not_papers for loc in _locations(r.ref)],
            )
        )
    if refs.not_cited:
        out.append(
            Finding(
                check_id="refs.not_cited",
                severity=Severity.NOT_CHECKED,
                title="Bib entries not cited",
                detail=_not_cited_detail(refs.not_cited),
            )
        )
    return out
