"""Form-level checks on the Responsible NLP checklist: unanswered items,
claims without pointers, broken pointers, stub justifications, patterns."""

from __future__ import annotations

import re

from arrcheck.checklist_parser import normalize_section_refs
from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.form import ChecklistForm, Declaration, gate_ids
from arrcheck.precheck.report import RULES, Finding, Severity
from arrcheck.schemas import Answer, ParsedManuscript
from arrcheck.section_resolver import resolve_pointer

STUB_MAX_WORDS = 3
_STUB = re.compile(r"(n/?a|no|none|not applicable|-+)\.?", re.IGNORECASE)
# D3 (consent) and D4 (ethics review) apply to any data from people, so Yes under D=No is legitimate.
_INDEPENDENT_OF_GATE = frozenset({"D3", "D4"})
_NAMED_SECTION = re.compile(
    r"\b(sections?|sec\.|appendix|appendices|limitations?|ethics?|ethical|acknowledg\w*"
    r"|conclusions?|introduction|abstract|discussion|related work|results|evaluation"
    r"|experiments?|statement|tables?|figures?)\b",
    re.IGNORECASE,
)
_INLINE_ITEMS = {"E1"}  # authors describe AI-assistant use inline
_URL = RULES["responsible_nlp"]


def _finding(check_id: str, severity: Severity, title: str, detail: str) -> Finding:
    return Finding(
        check_id=check_id, severity=severity, title=title, detail=detail, rule_url=_URL
    )


def _shown(answer: Answer) -> str:
    return "N/A" if answer is Answer.NA else answer.value


def _is_stub(text: str | None) -> bool:
    stripped = (text or "").strip()
    return (
        not stripped
        or len(stripped.split()) <= STUB_MAX_WORDS
        or _STUB.fullmatch(stripped) is not None
    )


def form_findings(
    decls: list[Declaration] | None, form: ChecklistForm, ms: ParsedManuscript | None
) -> list[Finding]:
    if decls is None:
        return [
            _finding(
                "form.checklist",
                Severity.NOT_CHECKED,
                "Checklist not checked",
                "No checklist was given: pass --checklist answers.json or the .checklist.pdf.",
            )
        ]
    by_id = {d.item_id: d for d in decls}
    out: list[Finding] = []
    answered: dict[str, Declaration] = {}
    for item in form.items:
        if not item.has_answer:
            continue
        decl = by_id.get(item.item_id)
        if decl is None or decl.answer is None:
            out.append(
                _finding(
                    "form.unanswered",
                    Severity.BLOCKING,
                    "Checklist item left unanswered",
                    f"Item {item.item_id} has no answer.",
                )
            )
        elif decl.answer is Answer.UNPARSED:
            out.append(
                _finding(
                    "form.unparsed",
                    Severity.NOT_CHECKED,
                    "Checklist answer not read",
                    f"Item {item.item_id}: could not read the mark.",
                )
            )
        else:
            answered[item.item_id] = decl
            if decl.answer not in item.answers:
                allowed = ", ".join(_shown(a) for a in item.answers)
                out.append(
                    _finding(
                        "form.invalid_answer",
                        Severity.CHECK,
                        "Answer not allowed for this item",
                        f"Item {item.item_id} is answered {_shown(decl.answer)} "
                        f"but allows only {allowed}.",
                    )
                )

    gates = gate_ids(form)
    parent_of = {item.item_id: item.parent for item in form.items}
    for item_id, decl in answered.items():
        pointer = decl.section or decl.justification or ""
        if decl.answer is Answer.YES:
            if (
                item_id not in gates
                and item_id not in _INLINE_ITEMS
                and not normalize_section_refs(pointer)
                and not _NAMED_SECTION.search(pointer)
            ):
                out.append(
                    _finding(
                        "form.yes_without_pointer",
                        Severity.CHECK,
                        "Yes without a section pointer",
                        f"Item {item_id} is answered Yes but names no section.",
                    )
                )
        elif (
            decl.answer is Answer.NO
            and item_id not in gates
            and not (
                answered.get(parent_of[item_id] or "") is not None
                and answered[parent_of[item_id] or ""].answer is Answer.NO
            )
            and _is_stub(decl.justification)
        ):
            out.append(
                _finding(
                    "form.stub_justification",
                    Severity.CHECK,
                    "No without a real justification",
                    f"Item {item_id} is answered No with an empty or placeholder "
                    "justification.",
                )
            )
        if not normalize_section_refs(pointer):
            continue
        if ms is None:
            continue
        for ref in resolve_pointer(pointer, ms).unresolved:
            out.append(
                _finding(
                    "form.broken_pointer",
                    Severity.CHECK,
                    "Pointer matches no section",
                    f"Item {item_id}: {ref.raw!r} matches no section of the manuscript.",
                )
            )

    checked = [i.item_id for i in form.items if i.has_answer and i.item_id not in gates]
    if checked and all(
        answered.get(item_id) is not None and answered[item_id].answer is Answer.YES
        for item_id in checked
    ):
        out.append(
            _finding(
                "form.all_yes",
                Severity.CHECK,
                "Every item answered Yes",
                "All answered items are Yes; confirm each one applies.",
            )
        )
    for item in form.items:
        parent = answered.get(item.parent or "")
        child = answered.get(item.item_id)
        if (
            parent
            and child
            and item.item_id not in _INDEPENDENT_OF_GATE
            and parent.answer in (Answer.NO, Answer.NA)
            and child.answer is Answer.YES
        ):
            out.append(
                _finding(
                    "form.parent_child",
                    Severity.CHECK,
                    "Child answered Yes under a parent answered No or N/A",
                    f"Item {item.item_id} is Yes but its parent {item.parent} is {parent.answer}.",
                )
            )
    return out or [
        _finding("form.ok", Severity.OK, "Checklist form is consistent", "No issues.")
    ]


def check_form(inp: CheckInput) -> list[Finding]:
    return form_findings(inp.declarations, inp.form, inp.ms)
