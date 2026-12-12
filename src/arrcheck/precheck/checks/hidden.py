"""Hidden-text, prompt-injection and leftover-marker checks."""

from __future__ import annotations

import re

from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.pdf_facts import TextRun
from arrcheck.precheck.report import Finding, Location, Severity
from arrcheck.schemas import BBox

INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above)"
    r"|disregard (the|all|previous)"
    r"|(as|you are) an? (ai|llm|language model|assistant)"
    r"|(give|write|recommend) .{0,40}(positive|accept|high (score|rating))"
    r"|(llm|ai|language model|reviewer)s?\b.{0,60}\b(instruction|prompt|review)"
    r"|(do not|don't|never)\s+(mention|highlight|discuss|point out|criticize)\s+(any\s+)?"
    r"(weakness|negative|flaw|limitation|shortcoming)"
    r"|(rate|score|grade)\s+(this|the)\s+(paper|submission|work)\b.{0,30}\b"
    r"(excellent|outstanding|highly|positively|accept)"
    r"|pretend\s+(that\s+)?(the|this)\s+(paper|submission|experiments?|results?|method|work)",
    re.IGNORECASE,
)

_WHITE = 0.95
_MIN_HIDDEN_ALNUM = 3  # fewer letters or digits than this is a layout artifact
_TINY = 2.0
_OCR_FRACTION = 0.5
_FILL_FRACTION = 0.5  # white text is a background case only if fills cover this much
_MARKERS = (
    re.compile(r"\bTODO\b"),
    re.compile(r"\bXXX\b"),
    re.compile(r"\bFIXME\b"),
    re.compile(r"\?\?"),
    re.compile(r"\[\?\]"),
)


_LEADING_NUMBER = re.compile(r"^\s*\d+(\.\d+)*\.?\s*")


def _is_references(title: str) -> bool:
    bare = _LEADING_NUMBER.sub("", title.casefold())
    return bare.startswith(("reference", "bibliograph"))


def _intersects(a: BBox, b: BBox) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _inside_fraction(run: BBox, rect: BBox) -> float:
    area = (run[2] - run[0]) * (run[3] - run[1])
    if area <= 0:
        cx, cy = (run[0] + run[2]) / 2, (run[1] + run[3]) / 2
        return 1.0 if rect[0] <= cx <= rect[2] and rect[1] <= cy <= rect[3] else 0.0
    w = min(run[2], rect[2]) - max(run[0], rect[0])
    h = min(run[3], rect[3]) - max(run[1], rect[1])
    return max(w, 0.0) * max(h, 0.0) / area


def _is_hidden(
    run: TextRun, page_rect: BBox, images: list[BBox], fills: list[BBox]
) -> bool:
    if run.render_mode == 3 or run.opacity <= 0.0:
        return True
    if not _intersects(run.bbox, page_rect):
        return True
    over_image = any(_intersects(run.bbox, r) for r in images)
    if run.size < _TINY and not over_image:
        return True
    return (
        run.color is not None
        and all(c >= _WHITE for c in run.color)
        and not over_image
        and sum(_inside_fraction(run.bbox, r) for r in fills) < _FILL_FRACTION
    )


def _location(runs: list[TextRun]) -> Location:
    first = runs[0]
    return Location(
        page=first.page, bbox=first.bbox, quote=" ".join(r.text for r in runs)[:200]
    )


def _hidden_groups(inp: CheckInput) -> list[tuple[list[TextRun], bool]]:
    """Consecutive hidden runs per page, each with whether all are OCR over an image."""
    facts = inp.facts
    groups: list[tuple[list[TextRun], bool]] = []
    current: list[TextRun] = []
    ocr_flags: list[bool] = []

    def flush() -> None:
        if current:
            groups.append((list(current), all(ocr_flags)))
        current.clear()
        ocr_flags.clear()

    for run in facts.runs:
        if current and current[-1].page != run.page:
            flush()
        page_rect = facts.page_rects[run.page - 1]
        images = [b for p, b in facts.image_rects if p == run.page]
        fills = [b for p, b in facts.filled_rects if p == run.page]
        if not _is_hidden(run, page_rect, images, fills):
            flush()
            continue
        current.append(run)
        ocr_flags.append(
            any(_inside_fraction(run.bbox, r) >= _OCR_FRACTION for r in images)
        )
    flush()
    return groups


def check_hidden_text(inp: CheckInput) -> list[Finding]:
    injected: list[Location] = []
    benign: list[Location] = []
    for runs, is_ocr in _hidden_groups(inp):
        joined = " ".join(r.text for r in runs)
        if INJECTION.search(joined):
            injected.append(_location(runs))
        elif not is_ocr and sum(ch.isalnum() for ch in joined) >= _MIN_HIDDEN_ALNUM:
            benign.append(_location(runs))

    findings: list[Finding] = []
    if injected:
        findings.append(
            Finding(
                check_id="hidden.injection",
                severity=Severity.BLOCKING,
                title="Hidden text addresses a model or reviewer",
                detail="Invisible, white or tiny text reads like an instruction to an "
                "AI system or reviewer. Remove it before submitting.",
                locations=injected,
            )
        )
    if benign:
        findings.append(
            Finding(
                check_id="hidden.text",
                severity=Severity.CHECK,
                title="Hidden text found",
                detail="Text that is invisible, white, tiny or off the page. Confirm it is "
                "intended, or remove it.",
                locations=benign,
            )
        )
    if not findings:
        findings.append(
            Finding(
                check_id="hidden.text",
                severity=Severity.OK,
                title="No hidden text",
                detail="No invisible, white, tiny or off-page text found.",
            )
        )
    return findings


def check_leftovers(inp: CheckInput) -> list[Finding]:
    marker_locs: list[Location] = []
    for span in inp.ms.spans:
        for pattern in _MARKERS:
            if pattern.pattern == r"\?\?" and _is_references(span.section_title):
                continue
            m = pattern.search(span.text)
            if m:
                marker_locs.append(
                    Location(page=span.page, bbox=span.bbox, quote=span.text[:200])
                )
                break

    findings: list[Finding] = []
    if marker_locs:
        findings.append(
            Finding(
                check_id="leftover.markers",
                severity=Severity.CHECK,
                title="Leftover markers in the text",
                detail="TODO/XXX/FIXME markers or unresolved references ('??', '[?]').",
                locations=marker_locs,
            )
        )
    annots = inp.facts.annotations
    if annots:
        notes = "; ".join(
            f"p{a.page} {a.kind}: {a.content or '(empty)'}" for a in annots
        )
        findings.append(
            Finding(
                check_id="leftover.annotations",
                severity=Severity.CHECK,
                title="PDF annotations present",
                detail=f"Comments or markup left in the PDF: {notes}",
                locations=[
                    Location(page=a.page, bbox=a.bbox, quote=a.content or None)
                    for a in annots
                ],
            )
        )
    if not findings:
        findings.append(
            Finding(
                check_id="leftover.markers",
                severity=Severity.OK,
                title="No leftovers",
                detail="No TODO markers, unresolved references or PDF annotations found.",
            )
        )
    return findings
