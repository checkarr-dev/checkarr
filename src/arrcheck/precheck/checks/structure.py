"""Structure checks: Limitations presence and placement, and the page limit."""

from __future__ import annotations

import re

from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.report import RULES, Finding, Location, Severity
from arrcheck.schemas import ParsedManuscript, TextSpan

_NUMBERING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[A-Z](?:\.\d+)*\.?)\s+")
_POST_BODY_TITLE = re.compile(r"^(limitation|ethic|broader impact|acknowledg)")
# Whole title only: body sections such as "Reference-based Segmentation" are not References.
_REFERENCES_TITLE = re.compile(r"(references?|bibliography)\W*")
_RUN_IN_LIMITATIONS = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(?:Limitations|LIMITATIONS)\s*[.:]")
_APPENDIX_ID = re.compile(r"^[A-Z](\.\d+)*$")


def _norm_title(title: str) -> str:
    return _NUMBERING.sub("", title).strip().casefold()


_ETHICS_TITLE = re.compile(r"^(ethic|broader impact)")


def is_ethics_title(title: str) -> bool:
    """Whether ``title`` heads an ethics or broader-impact section."""
    return bool(_ETHICS_TITLE.match(_norm_title(title)))


def _is_limitations(title: str) -> bool:
    return _norm_title(title).startswith("limitation")


def _is_references(title: str) -> bool:
    return bool(_REFERENCES_TITLE.fullmatch(_norm_title(title)))


def _is_post_body(section_id: str, title: str) -> bool:
    return bool(
        _POST_BODY_TITLE.match(_norm_title(title)) or _is_references(title)
        or _APPENDIX_ID.match(section_id)
    )


def _first_span(ms: ParsedManuscript, section_ids: set[str]) -> TextSpan | None:
    spans = [s for s in ms.spans if s.section_id in section_ids]
    return min(spans, key=lambda s: s.reading_order) if spans else None


def _post_body_start(ms: ParsedManuscript) -> tuple[TextSpan, str] | None:
    """First span (reading order) of the first post-body section, with its id."""
    for sec in ms.sections:
        if _is_post_body(sec.section_id, sec.title):
            span = _first_span(ms, {sec.section_id})
            if span is not None:
                return span, sec.section_id
    return None


def body_end(ms: ParsedManuscript) -> tuple[int, str] | None:
    """Last body page and id of the first post-body section, or None if not found."""
    start = _post_body_start(ms)
    if start is None:
        return None
    span, section_id = start
    body = [s for s in ms.spans if s.reading_order < span.reading_order]
    if not body:
        return None
    return max(s.page for s in body), section_id


def _span_location(span: TextSpan) -> Location:
    return Location(page=span.page, bbox=span.bbox, quote=span.text[:80])


def _run_in_limitations(ms: ParsedManuscript) -> tuple[TextSpan, str] | None:
    """A body line that starts "Limitations." or "Limitations:" before References."""
    refs = [s for s in ms.sections if _is_references(s.title)]
    ref_span = _first_span(ms, {s.section_id for s in refs})
    if ref_span is not None:
        cutoff = ref_span.reading_order
    else:
        start = _post_body_start(ms)
        if start is None:
            return None
        cutoff = start[0].reading_order
    for span in sorted(ms.spans, key=lambda s: s.reading_order):
        if span.reading_order >= cutoff:
            break
        if span.section_id == "front":
            continue
        for line in span.text.splitlines():
            if _RUN_IN_LIMITATIONS.match(line):
                return span, line.strip()
    return None


def check_limitations(inp: CheckInput) -> list[Finding]:
    ms = inp.ms
    lim = [s for s in ms.sections if _is_limitations(s.title)]
    refs = [s for s in ms.sections if _is_references(s.title)]
    url = RULES["cfp"]

    findings: list[Finding] = []
    if not lim:
        if _post_body_start(ms) is None:
            findings.append(
                Finding(
                    check_id="structure.limitations_missing",
                    severity=Severity.NOT_CHECKED,
                    title="Limitations section not checked",
                    detail=(
                        "Could not find where the main text ends or any "
                        "References heading, so the parse may have missed "
                        "the Limitations heading; not located in the PDF."
                    ),
                    rule_url=url,
                )
            )
        elif (run_in := _run_in_limitations(ms)) is not None:
            span, line = run_in
            findings.append(
                Finding(
                    check_id="structure.limitations_missing",
                    severity=Severity.CHECK,
                    title="Limitations is a paragraph title, not a section",
                    detail=(
                        f"Limitations appears only as a paragraph title on p. "
                        f"{span.page}; ARR asks for a section titled Limitations."
                    ),
                    rule_url=url,
                    locations=[Location(page=span.page, bbox=span.bbox, quote=line[:80])],
                )
            )
        else:
            findings.append(
                Finding(
                    check_id="structure.limitations_missing",
                    severity=Severity.BLOCKING,
                    title="No Limitations section",
                    detail=(
                        "ARR requires a Limitations section; none was found. "
                        "It applies to the paper as a whole, so there is no "
                        "single page to point at."
                    ),
                    rule_url=url,
                )
            )
        return findings

    findings.append(
        Finding(
            check_id="structure.limitations_missing",
            severity=Severity.OK,
            title="Limitations section present",
            detail="A Limitations section was found.",
            rule_url=url,
        )
    )

    lim_span = _first_span(ms, {s.section_id for s in lim})
    ref_span = _first_span(ms, {s.section_id for s in refs})
    if ref_span is None or lim_span is None:
        findings.append(
            Finding(
                check_id="structure.limitations_after_references",
                severity=Severity.NOT_CHECKED,
                title="Limitations placement not checked",
                detail="Could not find a References section to compare against.",
                rule_url=url,
            )
        )
    elif lim_span.reading_order > ref_span.reading_order:
        findings.append(
            Finding(
                check_id="structure.limitations_after_references",
                severity=Severity.BLOCKING,
                title="Limitations placed after References",
                detail="The Limitations section must come before the References.",
                rule_url=url,
                locations=[_span_location(lim_span)],
            )
        )
    else:
        findings.append(
            Finding(
                check_id="structure.limitations_after_references",
                severity=Severity.OK,
                title="Limitations placed before References",
                detail="Limitations comes before the References.",
                rule_url=url,
            )
        )
    return findings


def check_page_limit(inp: CheckInput) -> list[Finding]:
    url = RULES["cfp"]
    end = body_end(inp.ms)
    if end is None:
        return [
            Finding(
                check_id="structure.page_limit",
                severity=Severity.NOT_CHECKED,
                title="Page limit not checked",
                detail=(
                    "Could not find where the main text ends (no Limitations, "
                    "References or appendix heading was parsed); not located "
                    "in the PDF."
                ),
                rule_url=url,
            )
        ]
    last_page, section_id = end
    if last_page <= inp.page_limit:
        return [
            Finding(
                check_id="structure.page_limit",
                severity=Severity.OK,
                title="Main text within the page limit",
                detail=f"Main text ends on page {last_page}; limit is {inp.page_limit}.",
                rule_url=url,
            )
        ]
    start = _post_body_start(inp.ms)
    assert start is not None
    cutoff = start[0].reading_order
    locations: list[Location] = []
    seen: set[int] = set()
    for span in sorted(inp.ms.spans, key=lambda s: s.reading_order):
        if span.reading_order >= cutoff:
            break
        if span.page > inp.page_limit and span.page not in seen:
            seen.add(span.page)
            locations.append(_span_location(span))
    return [
        Finding(
            check_id="structure.page_limit",
            severity=Severity.BLOCKING,
            title="Main text exceeds the page limit",
            detail=(
                f"Main text runs to page {last_page} (before section "
                f"'{section_id}'); the limit is {inp.page_limit}."
            ),
            rule_url=url,
            locations=locations,
        )
    ]
