"""The author's local LLM gives an opinion on each citation warning.

The opinion never removes a warning: it is shown next to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from arrcheck.refs.model import LLMOpinion, ReferenceResult, RefStatus, SourceRecord

if TYPE_CHECKING:
    from arrcheck.local_llm import LocalLLM

WARNING_STATUSES = frozenset({RefStatus.PARTIAL_MAJOR, RefStatus.NOT_FOUND})

_LABELS = frozenset({"likely_real", "likely_harmless"})

SYSTEM = (
    "You check one reference from a research paper. A reference checker "
    "compared the citation with records from scholarly databases and raised "
    "a warning. Decide whether the warning points to a real problem.\n"
    'Labels: "likely_real" = the citation has a real error the author should '
    'fix; "likely_harmless" = same work, differences are formatting, name '
    "forms, versions, or the database is missing it.\n"
    'Reply with JSON only: {"label": "likely_real" | "likely_harmless", '
    '"explanation": "one short sentence"}.'
)


def _record_lines(rec: SourceRecord) -> list[str]:
    return [
        f"- source: {rec.source}",
        f"  title: {rec.title}",
        f"  authors: {', '.join(rec.authors)}",
        f"  year: {rec.year if rec.year is not None else ''}",
        f"  venue: {rec.venue}",
    ]


def opinion_prompt(result: ReferenceResult) -> str:
    """The reference data only: citation, database records and checker notes."""
    ref = result.ref
    if ref.origin == "bib":
        lines = ["BibTeX entry:", ref.raw, ""]
        if ref.pdf_raw:
            lines += ["Printed in the paper:", ref.pdf_raw, ""]
    else:
        lines = ["Citation as written:", ref.pdf_raw or ref.raw, ""]
    records = result.versions or ([result.closest] if result.closest else [])
    if result.versions:
        lines.append("Database records for this work:")
    elif records:
        lines.append("Closest database record found:")
    else:
        lines.append("No database record found.")
    for rec in records:
        lines.extend(_record_lines(rec))
    notes = [result.note] if result.note else []
    notes += [f"{d.field}: {d.note}" for d in result.diffs if d.note]
    lines += ["", f"Checker result: {result.status.value}"]
    if notes:
        lines.append("Checker notes:")
        lines.extend(f"- {n}" for n in notes)
    return "\n".join(lines)


def _has_label(reply: dict) -> bool:
    return reply.get("label") in _LABELS


def _opinion(reply: object) -> LLMOpinion:
    if not isinstance(reply, dict) or reply.get("label") not in _LABELS:
        return LLMOpinion(label=None, explanation="")
    explanation = reply.get("explanation")
    return LLMOpinion(
        label=reply["label"],
        explanation=explanation.strip() if isinstance(explanation, str) else "",
    )


def add_opinions(results: list[ReferenceResult], client: LocalLLM) -> list[ReferenceResult]:
    """Same rows in the same order; warning rows get `llm_opinion`."""
    return [
        r.model_copy(
            update={"llm_opinion": _opinion(client.chat_json(SYSTEM, opinion_prompt(r), require=_has_label))}
        )
        if r.status in WARNING_STATUSES
        else r
        for r in results
    ]
