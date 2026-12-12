"""Group the pre-check findings by the questions of the ARR reviewer checklist."""

from __future__ import annotations

from dataclasses import dataclass

from arrcheck.precheck.checks.structure import is_ethics_title
from arrcheck.precheck.form import ReviewerForm
from arrcheck.precheck.report import (
    Finding,
    Location,
    QuestionStatus,
    ReviewerQuestion,
    Severity,
)
from arrcheck.precheck.suggest import human_participant_mentions
from arrcheck.schemas import ParsedManuscript

__all__ = ["reviewer_questions"]

_MAX_POINTERS = 4
_JUDGMENT = frozenset({"appropriateness", "need_ethics_review", "other_issues"})
_JUDGMENT_TEXT = "Your judgment: the PDF cannot answer this."
_UNMAPPED_TEXT = "Not checked by CheckARR."


@dataclass(frozen=True)
class _Question:
    # An entry ending in "." or "_" is a prefix; any other matches one id exactly.
    prefixes: tuple[str, ...]
    errors: frozenset[str]
    checked: str

    def maps(self, check_id: str) -> bool:
        if check_id in self.errors:
            return True
        return any(
            check_id.startswith(p) if p.endswith((".", "_")) else check_id == p
            for p in self.prefixes
        )


_MAP: dict[str, _Question] = {
    "formatting": _Question(
        ("layout.", "leftover.annotations", "not_checked.fonts"),
        frozenset({"error.appendix_columns", "error.leftovers"}),
        "Checks single-column appendices and leftover review annotations. "
        "Margins, fonts and paper size are not checked.",
    ),
    "length": _Question(
        ("structure.page_limit",),
        frozenset({"error.page_limit"}),
        "Checks the main text against the page limit (long: 8, short: 4, or --page-limit).",
    ),
    "anonymity": _Question(
        ("anon.",),
        frozenset({"error.author_names", "error.metadata", "error.links", "error.acknowledgements"}),
        "Checks PDF metadata, personal links and acknowledgements; author names only with --authors.",
    ),
    "limitations": _Question(
        ("structure.limitations_",),
        frozenset({"error.limitations"}),
        "Checks that a section titled Limitations exists and comes before the references.",
    ),
    "overall_level": _Question(
        ("hidden.", "leftover.markers", "refs.", "not_checked.citations"),
        frozenset({"error.hidden_text", "error.leftovers", "error.references"}),
        "Checks for hidden text, prompts to reviewers or models, and leftover TODO or ?? markers; "
        "references only with --check-refs (links in references are not opened in reviewer mode).",
    ),
    "responsible_checklist": _Question(
        ("form.",),
        frozenset({"error.form"}),
        "Checks the authors' checklist answers for gaps and broken pointers, only with --checklist.",
    ),
}


def _status(findings: list[Finding]) -> QuestionStatus:
    if any(f.severity in (Severity.CHECK, Severity.BLOCKING) for f in findings):
        return "found"
    if any(f.severity is Severity.OK for f in findings):
        return "nothing_found"
    return "not_checked"


def _unchecked(findings: list[Finding]) -> list[str]:
    return [
        f"{f.title} (the check failed)" if f.check_id.startswith("error.") else f.title
        for f in findings
        if f.severity is Severity.NOT_CHECKED
    ]


def _ethics_pointers(ms: ParsedManuscript) -> list[Location]:
    ethics = {s.section_id for s in ms.sections if is_ethics_title(s.title)}
    firsts: dict[str, Location] = {}
    for span in sorted(ms.spans, key=lambda s: s.reading_order):
        if span.section_id in ethics and span.section_id not in firsts:
            firsts[span.section_id] = Location(page=span.page, bbox=span.bbox, quote=span.text)
    pointers = list(firsts.values())
    if len(pointers) < _MAX_POINTERS:
        pointers += [
            Location(page=s.page, bbox=s.bbox, quote=s.text) for s in human_participant_mentions(ms)
        ]
    return pointers[:_MAX_POINTERS]


def reviewer_questions(
    form: ReviewerForm, findings: list[Finding], ms: ParsedManuscript
) -> list[ReviewerQuestion]:
    """One entry per question of ``form``, in form order, with the findings it maps to."""
    out: list[ReviewerQuestion] = []
    for item in sorted(form.items, key=lambda i: i.order):
        if item.field in _JUDGMENT:
            out.append(ReviewerQuestion(
                field=item.field,
                question=item.question,
                status="your_judgment",
                checked=_JUDGMENT_TEXT,
                pointers=_ethics_pointers(ms) if item.field == "need_ethics_review" else [],
            ))
            continue
        spec = _MAP.get(item.field)
        if spec is None:
            out.append(ReviewerQuestion(
                field=item.field, question=item.question, status="not_checked", checked=_UNMAPPED_TEXT
            ))
            continue
        mapped = [f for f in findings if spec.maps(f.check_id)]
        out.append(ReviewerQuestion(
            field=item.field,
            question=item.question,
            status=_status(mapped),
            checked=spec.checked,
            not_checked=_unchecked(mapped),
            findings=mapped,
        ))
    return out
