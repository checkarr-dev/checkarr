"""Suggest checklist passages with the author's local LLM.

The LLM reads the paper one section at a time and quotes the sentences that
answer the looked-up questions. A quote counts only if the grounder finds it
in the paper; the LLM never judges the author's answers.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from arrcheck.grounder import Passage, ground_passages
from arrcheck.json_reply import estimate_tokens
from arrcheck.local_llm import LocalLLM
from arrcheck.precheck.form import ChecklistForm, FormItem
from arrcheck.precheck.report import LLMSuggestion, Location
from arrcheck.precheck.suggest import _SENTENCE_END, _cues, _is_candidate, section_label
from arrcheck.schemas import ParsedManuscript, TextSpan

__all__ = ["check_context", "llm_suggest", "min_context", "section_chunks"]

_MAX_LOCATIONS = 2
_MAX_ANSWER_TOKENS = 1024
_SYSTEM = """\
You read one section of an NLP research paper submitted to ACL Rolling Review.
For each question below, find the sentences in this section that answer it.

Questions:
{questions}

Rules:
- Copy each quote exactly, word for word, from the section text in the user
  message: one or two whole sentences, no paraphrase, no ellipsis. Quote only
  the paper, never from the questions or their guidance above.
- Answer only the questions this section answers. If it answers none, reply
  {{"answers": []}}.
- Do not judge whether the authors' checklist answers are right; only point to
  the passages.
- "reason" is one short sentence on why the quote answers the question.

Reply with JSON only:
{{"answers": [{{"item_id": "A1", "quote": "...", "reason": "..."}}]}}"""


def section_chunks(ms: ParsedManuscript, context_tokens: int) -> list[tuple[str, list[TextSpan]]]:
    """Candidate spans grouped by section in reading order, split to fit the budget.

    A section longer than ``context_tokens`` is split at span boundaries into
    chunks that repeat its title; a single span over the budget is its own chunk.
    """
    chunks: list[tuple[str, list[TextSpan]]] = []
    section: tuple[str, str] | None = None
    chars = 0
    for span in sorted((s for s in ms.spans if _is_candidate(s)), key=lambda s: s.reading_order):
        key = (span.section_id, span.section_title)
        size = len(span.text) + 2
        if key != section or (chars and estimate_tokens(chars + size) > context_tokens):
            chunks.append((span.section_title, []))
            section, chars = key, 0
        chunks[-1][1].append(span)
        chars += size
    return chunks


def _lookup_items(form: ChecklistForm) -> list[FormItem]:
    return [item for item in form.items if item.has_answer and item.lookup]


def min_context(form: ChecklistForm) -> int:
    """The smallest context window, in tokens, that leaves room for section text."""
    instructions = estimate_tokens(len(_system_prompt(_lookup_items(form))))
    return instructions + _MAX_ANSWER_TOKENS + 1


def check_context(form: ChecklistForm, context_tokens: int) -> None:
    """Raise ValueError if ``context_tokens`` leaves no room for section text."""
    least = min_context(form)
    if context_tokens < least:
        raise ValueError(
            f"an LLM context of {context_tokens} tokens is too small: the instructions take"
            f" about {least - 1 - _MAX_ANSWER_TOKENS} tokens and the answer up to"
            f" {_MAX_ANSWER_TOKENS}; use a context above {least - 1} tokens"
        )


def _system_prompt(items: list[FormItem]) -> str:
    cues = _cues()
    questions = "\n".join(
        f"- {item.item_id}: {item.question} (Guidance: {cues[item.cue].guidance})"
        for item in items
    )
    return _SYSTEM.format(questions=questions)


@dataclass(frozen=True)
class _Answer:
    item_id: str
    quote: str
    reason: str


def _paper_text(passage: Passage) -> str:
    """The whole sentence(s) of the paper the grounded quote falls in, as printed."""
    text = passage.text
    start, end = 0, len(text)
    for boundary in _SENTENCE_END.finditer(text):
        if boundary.end() <= passage.start:
            start = boundary.end()
        elif boundary.start() >= passage.end:
            end = boundary.start()
            break
    return " ".join(text[start:end].split())


def _has_answers(reply: dict) -> bool:
    return isinstance(reply.get("answers"), list)


def _answers(reply: dict | None, item_ids: set[str]) -> list[_Answer] | None:
    """Usable answers from one reply, or None if the call failed or the reply is malformed."""
    answers = reply.get("answers") if isinstance(reply, dict) else None
    if not isinstance(answers, list):
        return None
    usable = []
    for entry in answers:
        if not isinstance(entry, dict):
            continue
        item_id, quote, reason = entry.get("item_id"), entry.get("quote"), entry.get("reason")
        if not (isinstance(item_id, str) and item_id in item_ids and isinstance(quote, str)):
            continue
        if quote.strip():
            text = reason if isinstance(reason, str) else ""
            usable.append(_Answer(item_id, quote.strip(), text))
    return usable


def llm_suggest(
    ms: ParsedManuscript,
    form: ChecklistForm,
    client: LocalLLM,
    *,
    pdf_path: Path | None = None,
    context_tokens: int = 6000,
    progress: Callable[[str], None] | None = None,
) -> dict[str, LLMSuggestion]:
    """One LLM suggestion per looked-up form item, keyed by item ID.

    ``context_tokens`` is the model's context window: the instructions and
    the longest answer are taken off it, and the rest holds section text.
    Raises ValueError if nothing is left.
    """
    items = _lookup_items(form)
    if not items:
        return {}
    check_context(form, context_tokens)
    item_ids = {item.item_id for item in items}
    system = _system_prompt(items)
    budget = context_tokens - estimate_tokens(len(system)) - _MAX_ANSWER_TOKENS

    shown: list[tuple[list[TextSpan], list[_Answer]]] = []
    failed = False
    chunks = section_chunks(ms, budget)
    for number, (title, spans) in enumerate(chunks, start=1):
        if progress is not None:
            progress(f"LLM reading section {number}/{len(chunks)}: {title}")
        user = f"Section: {title}\n\n" + "\n\n".join(span.text for span in spans)
        raw = client.chat_json(system, user, max_tokens=_MAX_ANSWER_TOKENS, require=_has_answers)
        reply = _answers(raw, item_ids)
        if reply is None:
            failed = True
        elif reply:
            shown.append((spans, reply))

    # Each quote must be in the section text it was read from: the rest of the
    # paper (front matter, references, other sections) can neither verify it
    # nor make it ambiguous.
    grounded: dict[str, list[tuple[float, int, _Answer, Location, str]]] = {}
    quoted: set[str] = set()
    order = 0
    with pymupdf.open(pdf_path) if pdf_path is not None else nullcontext() as pdf:
        for spans, answers in shown:
            view = ms.model_copy(update={"spans": spans})
            passages = ground_passages([a.quote for a in answers], view, pdf=pdf)
            for answer, passage in zip(answers, passages, strict=True):
                order += 1
                quoted.add(answer.item_id)
                match = passage.match
                if not match.verified or match.page is None:
                    continue
                span = next(s for s in spans if s.span_id == match.span_ids[0])
                location = Location(page=match.page, bbox=match.bbox, quote=_paper_text(passage))
                label = section_label(span.section_id, span.section_title)
                grounded.setdefault(answer.item_id, []).append(
                    (-match.match_score, order, answer, location, label)
                )

    result: dict[str, LLMSuggestion] = {}
    for item in items:
        found = sorted(grounded.get(item.item_id, []), key=lambda entry: entry[:2])
        if found:
            locations: list[Location] = []
            sections: list[str] = []
            for _, _, _, location, label in found:
                if any((loc.page, loc.bbox) == (location.page, location.bbox) for loc in locations):
                    continue
                locations.append(location)
                if label not in sections:
                    sections.append(label)
                if len(locations) == _MAX_LOCATIONS:
                    break
            result[item.item_id] = LLMSuggestion(
                status="found", reason=found[0][2].reason, sections=sections, locations=locations
            )
        elif item.item_id in quoted:
            result[item.item_id] = LLMSuggestion(status="not_grounded")
        elif failed:
            result[item.item_id] = LLMSuggestion(status="no_answer")
        else:
            result[item.item_id] = LLMSuggestion(status="nothing_found")
    return result
