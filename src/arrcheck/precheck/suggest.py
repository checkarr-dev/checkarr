"""Suggest where the paper answers each looked-up checklist question.

Deterministic: keyword and section-title cues pick the spans that qualify,
BM25 breaks ties among them. The engine reports a passage or "nothing found";
it never suggests the answer ``No``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path

from rank_bm25 import BM25Okapi

from arrcheck.grounder import ground_quotes
from arrcheck.precheck.form import ChecklistForm
from arrcheck.precheck.report import RULES, Finding, Location, Severity, Suggestion
from arrcheck.schemas import ParsedManuscript, TextSpan

__all__ = [
    "human_participant_mentions",
    "participant_findings",
    "section_label",
    "suggest",
]

_TOKEN = re.compile(r"[^\W_]+")
# Abbreviations whose period does not end a sentence ("et al. 2020", "Fig. 3").
_ABBREVIATIONS = ("et al.", "Fig.", "Figs.", "Sec.", "e.g.", "i.e.", "vs.", "Eq.", "Eqs.", "Tab.")
_SENTENCE_END = re.compile(
    r"(?<=[.!?])"
    + "".join(rf"(?<!\b{re.escape(a)})" for a in _ABBREVIATIONS)
    + r"\s+(?=[A-Z0-9])"
)
_NUMERIC_ID = re.compile(r"\d+(\.\d+)*")
_APPENDIX_ID = re.compile(r"[A-Z](\.|$)")
_REFERENCES = re.compile(r"^(references|bibliography)$", re.IGNORECASE)
_RELATED_WORK = re.compile(r"related work|background|prior work", re.IGNORECASE)
_MIN_TITLE_WORDS = 5
_MAX_LOCATIONS = 2
_PARTICIPANT_CUES = {"instructions", "recruitment_payment", "consent", "annotator_population"}


@dataclass(frozen=True)
class _ItemCues:
    guidance: str
    keywords: tuple[re.Pattern[str], ...]
    titles: tuple[re.Pattern[str], ...]
    query: tuple[str, ...]


@cache
def _cues() -> dict[str, _ItemCues]:
    text = files("arrcheck.precheck").joinpath("suggest_items.json").read_text(encoding="utf-8")
    return {
        cue: _ItemCues(
            guidance=entry["guidance"],
            keywords=tuple(re.compile(k, re.IGNORECASE) for k in entry.get("keywords", [])),
            titles=tuple(re.compile(t, re.IGNORECASE) for t in entry.get("titles", [])),
            query=tuple(_TOKEN.findall(entry.get("query", "").casefold())),
        )
        for cue, entry in json.loads(text).items()
    }


def section_label(section_id: str, title: str) -> str:
    """``4.1`` → ``Section 4.1``; ``A.2`` → ``Appendix A.2``; otherwise the title."""
    if _NUMERIC_ID.fullmatch(section_id):
        return f"Section {section_id}"
    if _APPENDIX_ID.match(section_id):
        return f"Appendix {section_id}"
    return title


def _is_candidate(span: TextSpan) -> bool:
    return span.section_id != "front" and not (
        span.section_id == "references" or _REFERENCES.match(span.section_title.strip())
    )


def _evidence_sentence(text: str, first_hit: int | None) -> str:
    if first_hit is None:
        return text
    start = 0
    for boundary in _SENTENCE_END.finditer(text):
        if boundary.start() >= first_hit:
            return text[start : boundary.start()]
        start = boundary.end()
    return text[start:]


@dataclass(frozen=True)
class _Pick:
    span: TextSpan
    quote: str


def _picks(spans: list[TextSpan], bm25: list[float], cues: _ItemCues) -> list[_Pick]:
    top = max(bm25, default=0.0)
    scored: list[tuple[float, int, _Pick]] = []
    for index, span in enumerate(spans):
        hits = [m for k in cues.keywords for m in k.finditer(span.text)]
        title_match = any(t.search(span.section_title) for t in cues.titles) and (
            len(span.text.split()) >= _MIN_TITLE_WORDS
        )
        if not hits and not title_match:
            continue
        score = len(hits) + 2 * title_match + (bm25[index] / top if top > 0 else 0.0)
        first = min((m.start() for m in hits), default=None)
        scored.append((-score, span.reading_order, _Pick(span, _evidence_sentence(span.text, first))))
    scored.sort(key=lambda entry: entry[:2])
    picks: list[_Pick] = []
    for _, _, pick in scored:
        if all(p.span.section_id != pick.span.section_id for p in picks):
            picks.append(pick)
            if len(picks) == _MAX_LOCATIONS:
                break
    return picks


# Picks up to _MAX_LOCATIONS spans for one item from the candidate spans, their
# BM25 scores against the item query, and the item's cues.
_Picker = Callable[[list[TextSpan], list[float], _ItemCues], list[_Pick]]


def suggest(
    ms: ParsedManuscript, form: ChecklistForm, pdf_path: Path | None = None
) -> list[Suggestion]:
    """One suggestion per answerable form item, in form order."""
    return _suggest(ms, form, pdf_path, _picks)


def _suggest(
    ms: ParsedManuscript, form: ChecklistForm, pdf_path: Path | None, pick: _Picker
) -> list[Suggestion]:
    cues = _cues()
    spans = sorted((s for s in ms.spans if _is_candidate(s)), key=lambda s: s.reading_order)
    corpus = [_TOKEN.findall(span.text.casefold()) for span in spans]
    index = BM25Okapi(corpus) if any(corpus) else None
    picked: dict[str, list[_Pick]] = {}
    for item in form.items:
        if item.has_answer and item.lookup:
            item_cues = cues[item.cue]
            scores = (
                list(index.get_scores(list(item_cues.query))) if index else [0.0] * len(spans)
            )
            picked[item.item_id] = pick(spans, scores, item_cues)

    all_picks = [pick for picks in picked.values() for pick in picks]
    matches = ground_quotes([pick.quote for pick in all_picks], ms, pdf_path=pdf_path)
    located = {
        id(pick): (
            Location(page=match.page, bbox=match.bbox, quote=pick.quote)
            if match.verified and match.page is not None
            else Location(page=pick.span.page, bbox=pick.span.bbox, quote=pick.quote)
        )
        for pick, match in zip(all_picks, matches, strict=True)
    }

    suggestions = []
    for item in form.items:
        if not item.has_answer:
            continue
        guidance = cues[item.cue].guidance
        if not item.lookup:
            suggestions.append(
                Suggestion(
                    item_id=item.item_id,
                    question=item.question,
                    guidance=guidance,
                    mode="author",
                    status="author",
                )
            )
            continue
        picks = picked[item.item_id]
        suggestions.append(
            Suggestion(
                item_id=item.item_id,
                question=item.question,
                guidance=guidance,
                mode="lookup",
                status="found" if picks else "nothing_found",
                sections=[section_label(p.span.section_id, p.span.section_title) for p in picks],
                locations=[located[id(p)] for p in picks],
            )
        )
    return suggestions


def human_participant_mentions(ms: ParsedManuscript) -> list[TextSpan]:
    """Spans that mention annotators or participants outside Related Work."""
    keywords = _cues()["participants"].keywords
    return [
        span
        for span in sorted(ms.spans, key=lambda s: s.reading_order)
        if _is_candidate(span)
        and not _RELATED_WORK.search(span.section_title)
        and any(k.search(span.text) for k in keywords)
    ]


def participant_findings(
    suggestions: list[Suggestion], mentions: list[TextSpan], form: ChecklistForm
) -> list[Finding]:
    """A CHECK when the paper mentions participants but D details were not found."""
    if not mentions:
        return []
    participant_ids = {item.item_id for item in form.items if item.cue in _PARTICIPANT_CUES}
    missing = [
        s.item_id
        for s in suggestions
        if s.item_id in participant_ids and s.status == "nothing_found"
    ]
    if not missing:
        return []
    return [
        Finding(
            check_id="suggest.participants_missing",
            severity=Severity.CHECK,
            title="Paper mentions human participants, but some details were not found",
            detail=(
                f"No passage was found for {', '.join(missing)}. If the work involves "
                "annotators or participants, check that the paper reports these details "
                "or that the checklist justifies their absence."
            ),
            rule_url=RULES["responsible_nlp"],
            locations=[
                Location(page=span.page, bbox=span.bbox, quote=span.text)
                for span in mentions[:_MAX_LOCATIONS]
            ],
        )
    ]
