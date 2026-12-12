"""Render a pre-check report as one self-contained HTML file."""

from __future__ import annotations

import base64
from collections import Counter
from contextlib import nullcontext
from html import escape
from pathlib import Path

import pymupdf

from arrcheck.brand import icon_uri
from arrcheck.precheck.report import (
    Finding,
    LLMSuggestion,
    Location,
    Report,
    ReviewerQuestion,
    Severity,
    Suggestion,
)
from arrcheck.refs.model import (
    DiffKind,
    FieldDiff,
    LLMOpinion,
    ReferenceResult,
    RefStatus,
    SentQuery,
    SourceRecord,
)
from arrcheck.refs.normalize import strip_markup, title_tokens

CROP_MARGIN_PT = 40.0
CROP_DPI = 110
MAX_CROPS_PER_FINDING = 6
_HIGHLIGHT = (1.0, 0.85, 0.0)

_SECTIONS = [
    (Severity.BLOCKING, "BLOCKING", True),
    (Severity.CHECK, "CHECK", True),
    (Severity.NOT_CHECKED, "NOT CHECKED", True),
    (Severity.OK, "OK", False),
]

_CHECKLIST_LABEL = "CHECKLIST (suggestions; you answer on OpenReview)"

_STATUS_LABELS = {
    "found": "Problem found",
    "nothing_found": "No problem found",
    "not_checked": "Not checked",
    "your_judgment": "Your judgment",
}

_REVIEWER_NOTE = "CheckARR shows what it found; you answer each question on OpenReview."

_CSS = """
body{font:15px/1.45 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1b1b1b}
h1{display:flex;align-items:center;gap:.5em;overflow-wrap:anywhere;font-size:1.3rem;margin-bottom:.2rem}
h1 img{flex:none;border:0;margin:0}
.summary{font-weight:600;margin:.2rem 0 1.5rem;white-space:pre-line}
section,details{border:1px solid #ccc;border-radius:6px;margin:1rem 0;padding:.5rem 1rem}
summary,h2{font-size:1.05rem;font-weight:700;cursor:default}
.BLOCKING{border-color:#b00020}.CHECK{border-color:#c77700}.OK{border-color:#2e7d32}
article{border-top:1px solid #eee;padding:.6rem 0}article h3{font-size:1rem;margin:0}
.page{color:#666;font-weight:400}.detail{margin:.3rem 0}.quote{font-style:italic;color:#444}
img{max-width:100%;border:1px solid #aaa;margin:.4rem 0;display:block}
.badge{display:inline-block;border-radius:4px;padding:0 .4rem;margin-right:.4rem;font-size:.8rem;color:#fff}
.badge.MATCH{background:#2e7d32}.badge.PARTIAL_MINOR{background:#c77700}
.badge.PARTIAL_MAJOR{background:#b00020}.badge.NOT_FOUND{background:#6a1b9a}
.badge.UNVERIFIABLE{background:#616161}.badge.NOT_A_PAPER{background:#455a64}
table{border-collapse:collapse;margin:.4rem 0}td,th{border:1px solid #ddd;padding:.2rem .5rem;text-align:left}
mark{background:#ffe082}
.status{display:inline-block;border:1px solid #888;border-radius:4px;padding:0 .4rem;margin-left:.5rem;
font-size:.8rem;font-weight:400}
"""
# Added only to reports made with a local LLM, so reports without one stay as they were.
_LLM_CSS = """.badge.LLM{background:#1565c0}.badge.rule{background:#616161}
.badge.likely_real{background:#b00020}.badge.likely_harmless{background:#2e7d32}
.llm{margin:.2rem 0}
"""
_NOTHING_FOUND = "Nothing found: add it, or answer No with a justification"
_LLM_STATUS = {
    "nothing_found": "LLM found no passage that answers this",
    "not_grounded": "the LLM's quote was not found in the paper",
    "no_answer": "LLM did not answer",
}
_LLM_BADGE = '<span class="badge LLM">LLM</span>'


def summary_text(report: Report) -> str:
    if report.mode == "reviewer":
        n = Counter(q.status for q in report.reviewer or [])
        text = (
            f"Reviewer checklist: problem found {n['found']} · no problem found {n['nothing_found']} · "
            f"not checked {n['not_checked']} · your judgment {n['your_judgment']}"
        )
        return text if report.references is None else f"{text}\n{_refs_line(report)}"
    c = report.counts()
    text = (
        f"BLOCKING {c[Severity.BLOCKING]} · CHECK {c[Severity.CHECK]} · "
        f"OK {c[Severity.OK]} · NOT CHECKED {c[Severity.NOT_CHECKED]}"
    )
    if report.suggestions:
        lookup = [s for s in report.suggestions if s.mode == "lookup"]
        found = sum(1 for s in lookup if s.status == "found")
        text += f" · checklist {found}/{len(lookup)} found"
    if report.references is None:
        return text
    return f"{text}\n{_refs_line(report)}"


def _refs_line(report: Report) -> str:
    n = Counter(r.status for r in report.references or [])
    return (
        f"References: {n[RefStatus.MATCH]} match, {n[RefStatus.PARTIAL_MINOR]} minor, "
        f"{n[RefStatus.PARTIAL_MAJOR]} major, {n[RefStatus.NOT_FOUND]} not found, "
        f"{n[RefStatus.UNVERIFIABLE]} unverifiable, {n[RefStatus.NOT_A_PAPER]} not a paper"
    )


def _title_text(report: Report) -> str:
    kind = f"{report.length} paper" if report.length else "BibTeX references only"
    text = f"CheckARR {report.tool_version} · {report.paper} · {kind} · {report.runtime_s:.1f} s"
    return text + " · reviewer view" if report.mode == "reviewer" else text


def llm_text(report: Report) -> str | None:
    """The local LLM used, and how many of its calls failed; None without one."""
    run = report.llm
    if run is None:
        return None
    return f"LLM: {run.model} at {run.base_url}, {run.calls} calls, {run.failed} failed"


def header_text(report: Report) -> str:
    """The report's title line, then the LLM line when a local LLM was used."""
    llm = llm_text(report)
    title = _title_text(report)
    return title if llm is None else f"{title}\n{llm}"


def crop_png(doc: pymupdf.Document, loc: Location) -> bytes | None:
    """Return PNG bytes of the located region, highlight drawn on a page copy."""
    if loc.bbox is None or not 1 <= loc.page <= doc.page_count:
        return None
    scratch = pymupdf.open()
    try:
        scratch.insert_pdf(doc, from_page=loc.page - 1, to_page=loc.page - 1)
        page = scratch[0]
        box = pymupdf.Rect(loc.bbox)
        page.draw_rect(box, color=None, fill=_HIGHLIGHT, fill_opacity=0.4)
        clip = pymupdf.Rect(
            box.x0 - CROP_MARGIN_PT,
            box.y0 - CROP_MARGIN_PT,
            box.x1 + CROP_MARGIN_PT,
            box.y1 + CROP_MARGIN_PT,
        ) & page.rect
        if clip.is_empty:
            return None
        png = page.get_pixmap(clip=clip, dpi=CROP_DPI).tobytes("png")
    finally:
        scratch.close()
    return png


def _crop(doc: pymupdf.Document, loc: Location) -> str | None:
    png = crop_png(doc, loc)
    return None if png is None else base64.b64encode(png).decode("ascii")


def _finding_html(finding: Finding, doc: pymupdf.Document | None) -> str:
    parts = [f"<article><h3>{escape(finding.title)}"]
    pages = sorted({loc.page for loc in finding.locations})
    if pages:
        label = ", ".join(str(p) for p in pages[:8]) + (", ..." if len(pages) > 8 else "")
        parts.append(f' <span class="page">p. {escape(label)}</span>')
    parts.append(f'</h3><p class="detail">{escape(finding.detail)}</p>')
    if finding.rule_url:
        url = escape(finding.rule_url, quote=True)
        parts.append(f'<p><a href="{url}">{escape(finding.rule_url)}</a></p>')
    parts.append(_locations_html(finding.locations, finding.title, doc))
    parts.append("</article>")
    return "".join(parts)


def _locations_html(locations: list[Location], label: str, doc: pymupdf.Document | None) -> str:
    """Quotes and highlighted crops of ``locations``, at most MAX_CROPS_PER_FINDING crops."""
    parts: list[str] = []
    shown = 0
    for loc in locations:
        if loc.quote:
            parts.append(f'<p class="quote">p. {loc.page}: {escape(loc.quote)}</p>')
        if doc is None or shown >= MAX_CROPS_PER_FINDING:
            continue
        data = _crop(doc, loc)
        if data is not None:
            shown += 1
            alt = escape(f"{label}, page {loc.page}", quote=True)
            parts.append(f'<img alt="{alt}" src="data:image/png;base64,{data}">')
    hidden = sum(1 for loc in locations if loc.bbox is not None) - shown
    if hidden > 0:
        parts.append(f'<p class="page">{hidden} more location(s) not shown.</p>')
    return "".join(parts)


def _question_html(q: ReviewerQuestion, doc: pymupdf.Document | None) -> str:
    parts = [
        f'<section class="question"><h2>{escape(q.question)}'
        f'<span class="status">{_STATUS_LABELS[q.status]}</span></h2>'
        f'<p class="detail">{escape(q.checked)}</p>'
    ]
    if q.not_checked:
        parts.append(f'<p class="detail">Not checked: {escape("; ".join(q.not_checked))}</p>')
    problems = [f for f in q.findings if f.severity in (Severity.BLOCKING, Severity.CHECK)]
    passed = [f for f in q.findings if f.severity is Severity.OK]
    parts.extend(_finding_html(f, doc) for f in problems)
    if passed:
        inner = "".join(_finding_html(f, doc) for f in passed)
        parts.append(f"<details><summary>Checked and passed ({len(passed)})</summary>{inner}</details>")
    parts.append(_locations_html(q.pointers, q.field, doc))
    parts.append("</section>")
    return "".join(parts)


def _passage_html(
    item_id: str, sections: list[str], locations: list[Location], doc: pymupdf.Document, badge: str = ""
) -> list[str]:
    parts = [f'<p class="detail">{badge}{escape("Yes · " + ", ".join(sections))}</p>']
    for loc in locations:
        if loc.quote:
            parts.append(f'<p class="quote">p. {loc.page}: {escape(loc.quote)}</p>')
    if locations:
        first = locations[0]
        data = _crop(doc, first)
        if data is not None:
            alt = escape(f"{item_id}, page {first.page}", quote=True)
            parts.append(f'<img alt="{alt}" src="data:image/png;base64,{data}">')
    return parts


def _llm_suggestion_html(s: Suggestion, llm: LLMSuggestion, doc: pymupdf.Document) -> list[str]:
    if llm.status != "found":
        return [f'<p class="detail">{_LLM_BADGE}{escape(_LLM_STATUS[llm.status])}</p>']
    parts = _passage_html(s.item_id, llm.sections, llm.locations, doc, _LLM_BADGE)
    if llm.reason:
        parts.insert(1, f'<p class="detail">{escape(llm.reason)}</p>')
    return parts


def _places(locations: list[Location]) -> set[tuple[int, object]]:
    return {(loc.page, loc.bbox) for loc in locations}


def _suggestion_html(s: Suggestion, doc: pymupdf.Document) -> str:
    parts = [f"<article><h3>{escape(s.question)}</h3>"]
    badge = ""
    if s.llm is not None:
        parts += _llm_suggestion_html(s, s.llm, doc)
        badge = '<span class="badge rule">keywords</span>'
    llm_shows_it = (
        s.llm is not None
        and s.llm.status == "found"
        and s.status == "found"
        and bool(s.locations)
        and _places(s.locations) <= _places(s.llm.locations)
    )
    if s.status == "found":
        if not llm_shows_it:
            parts += _passage_html(s.item_id, s.sections, s.locations, doc, badge)
    elif s.status == "nothing_found" and s.llm is not None and s.llm.status == "found":
        parts.append(f'<p class="detail">{badge}Keyword search found nothing.</p>')
    else:
        line = _NOTHING_FOUND if s.status == "nothing_found" else "You answer this"
        parts.append(
            f'<p class="detail">{badge}{line}</p><p class="guidance">{escape(s.guidance)}</p>'
        )
    parts.append("</article>")
    return "".join(parts)


_ROWS = [
    ("title", "Title"),
    ("authors", "Authors"),
    ("year", "Year"),
    ("venue", "Venue"),
    ("doi", "DOI"),
    ("arxiv_id", "arXiv"),
]
_SOURCE_ORDER = ["semantic_scholar", "dblp", "crossref", "arxiv", "web"]


def _field_text(obj: object, field: str) -> str:
    value = getattr(obj, field)
    if field == "authors":
        return ", ".join(value)
    return "" if value is None else str(value)


def _mark_names(names: list[str], marked: set[str]) -> str:
    return "; ".join(f"<mark>{escape(n)}</mark>" if n in marked else escape(n) for n in names)


def _mark_words(text: str, tokens: set[str]) -> str:
    """Mark each displayed word whose normalised tokens hit one of `tokens`."""
    words = strip_markup(text).split(" ")
    return " ".join(
        f"<mark>{escape(w)}</mark>" if tokens.intersection(title_tokens(w)) else escape(w)
        for w in words
    )


def _cells(field: str, result: ReferenceResult, diff: FieldDiff | None) -> tuple[str, str]:
    best = result.versions[0] if result.versions else None
    found = diff.found if diff else ""
    items = diff.items if diff else []
    if field == "authors":
        cited_marks = {
            i.cited for i in items if i.kind in (DiffKind.spelling, DiffKind.not_in_record)
        }
        found_marks = {
            i.found or i.cited
            for i in items
            if i.kind in (DiffKind.spelling, DiffKind.missing_from_citation)
        }
        if found:
            version = next((v for v in result.versions if "; ".join(v.authors) == found), None)
            rec_names = version.authors if version else found.split("; ")
        else:
            rec_names = best.authors if best else []
        return (
            _mark_names(result.ref.authors, cited_marks),
            _mark_names(rec_names, found_marks),
        )
    cited = _field_text(result.ref, field)
    record = found or (_field_text(best, field) if best else "")
    if field == "title":
        removed = {
            i.cited
            for i in items
            if i.kind in (DiffKind.word_removed, DiffKind.spelling) and i.cited
        }
        added = {
            i.found
            for i in items
            if i.kind in (DiffKind.word_added, DiffKind.spelling) and i.found
        }
        return _mark_words(cited, removed), _mark_words(record, added)
    return escape(cited), escape(record)


def _link(url: str) -> str:
    if url.startswith(("http://", "https://")):
        return f'<a href="{escape(url, quote=True)}">{escape(url)}</a>'
    return escape(url)


def _record_line(rec: SourceRecord) -> str:
    text = f"{rec.source}: {rec.title}"
    if rec.year is not None:
        text += f" ({rec.year})"
    line = escape(text)
    if rec.url:
        line += " " + _link(rec.url)
    return line


def _opinion_html(opinion: LLMOpinion) -> tuple[str, str]:
    """The opinion's badge for the summary line, and its explanation."""
    if opinion.label is None:
        return f" {_LLM_BADGE}LLM did not answer", ""
    text = opinion.label.replace("_", " ")
    badge = f' {_LLM_BADGE}<span class="badge {opinion.label}">{text}</span>'
    explanation = ""
    if opinion.explanation:
        explanation = f'<p class="llm">{_LLM_BADGE}{escape(opinion.explanation)}</p>'
    return badge, explanation


def _reference_html(result: ReferenceResult) -> str:
    ref = result.ref
    label = ref.key if ref.origin == "bib" else f"[{ref.key.removeprefix('pdf:')}]"
    status = result.status.value
    badge = f'<span class="badge {escape(status, quote=True)}">{escape(status)}</span>'
    opinion, explanation = ("", "") if result.llm_opinion is None else _opinion_html(result.llm_opinion)
    parts = [f"<details><summary>{badge}{escape(label)} {escape(ref.title)}{opinion}</summary>{explanation}"]
    diffs = {d.field: d for d in result.diffs}
    if result.versions:
        parts.append("<table><tr><th></th><th>cited</th><th>record</th><th>status</th></tr>")
        for field, name in _ROWS:
            diff = diffs.get(field)
            cited, record = _cells(field, result, diff)
            st = diff.status.value if diff else ""
            parts.append(
                f"<tr><th>{name}</th><td>{cited}</td><td>{record}</td><td>{escape(st)}</td></tr>"
            )
        parts.append("</table>")
        notes = [d for d in result.diffs if d.note]
        for d in notes:
            parts.append(f'<p class="detail">{escape(d.field)}: {escape(d.note)}</p>')
        parts.append(
            "<ul>" + "".join(f"<li>{_record_line(v)}</li>" for v in result.versions) + "</ul>"
        )
    if result.status is RefStatus.NOT_FOUND and result.closest is not None:
        parts.append(f'<p class="detail">Closest candidate: {_record_line(result.closest)}</p>')
    if (
        result.status in (RefStatus.UNVERIFIABLE, RefStatus.NOT_FOUND)
        and result.source_errors
    ):
        errs = "".join(
            f"<li>{escape(src)}: {escape(err)}</li>" for src, err in result.source_errors.items()
        )
        parts.append(f"<p>Source errors:</p><ul>{errs}</ul>")
    if result.note:
        parts.append(f'<p class="detail">{escape(result.note)}</p>')
    parts.append("</details>")
    return "".join(parts)


def _sent_html(sent: list[SentQuery]) -> str:
    items = [
        f"<li>{escape(q.source)} · {escape(q.kind)} · {escape(q.query)}</li>"
        for src in _SOURCE_ORDER
        for q in sent
        if q.source == src
    ]
    return f"<details><summary>Sent to external services</summary><ul>{''.join(items)}</ul></details>"


def _refs_html(report: Report) -> str:
    refs = report.references or []
    inner = "".join(_reference_html(r) for r in refs)
    return (
        f'<section class="refs"><h2>References ({len(refs)})</h2>{inner}'
        f"{_sent_html(report.sent or [])}</section>"
    )


def render_html(report: Report, pdf: Path | None) -> str:
    """One self-contained HTML document; OK findings are collapsed. Without ``pdf``
    (a .bib-only check) no PDF region is shown."""
    with pymupdf.open(pdf) if pdf is not None else nullcontext() as doc:
        body: list[str] = []
        if report.mode == "reviewer":
            body.append(f'<p class="detail">{escape(_REVIEWER_NOTE)}</p>')
            body.extend(_question_html(q, doc) for q in report.reviewer or [])
        for severity, label, is_open in _SECTIONS if report.mode != "reviewer" else []:
            if severity is Severity.OK and report.suggestions:
                inner = "".join(_suggestion_html(s, doc) for s in report.suggestions)
                body.append(
                    f'<section class="CHECKLIST"><h2>{_CHECKLIST_LABEL} '
                    f"({len(report.suggestions)})</h2>{inner}</section>"
                )
            items = [f for f in report.findings if f.severity is severity]
            if not items:
                continue
            inner = "".join(_finding_html(f, doc) for f in items)
            if is_open:
                body.append(
                    f'<section class="{severity.value}"><h2>{label} ({len(items)})</h2>{inner}</section>'
                )
            else:
                body.append(
                    f'<details class="{severity.value}"><summary>{label} ({len(items)})</summary>'
                    f"{inner}</details>"
                )
    if report.references is not None:
        body.append(_refs_html(report))
    llm = llm_text(report)
    css = _CSS if llm is None else _CSS + _LLM_CSS
    llm_line = "" if llm is None else f'<p class="llm">{escape(llm)}</p>'
    icon = icon_uri()
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<link rel="icon" type="image/png" href="{icon}">'
        f"<title>CheckARR: {escape(report.paper)}</title><style>{css}</style></head><body>"
        f'<h1><img src="{icon}" width="36" height="36" alt="">{escape(_title_text(report))}</h1>{llm_line}'
        f'<p class="summary">{escape(summary_text(report))}</p>' + "".join(body) + "</body></html>"
    )
