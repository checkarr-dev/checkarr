"""The ARR Responsible NLP checklist form and an author's declarations on it."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from arrcheck.checklist_parser import find_section_refs, read_entries
from arrcheck.schemas import Answer, StrictModel

_SUBSET_MARKER = "ACL 2026 subset"
_UNANSWERED = "left unanswered"
_ANSWERS = {"yes": Answer.YES, "no": Answer.NO, "n/a": Answer.NA, "na": Answer.NA}


class FormSource(StrictModel):
    """Where a form was taken from: a file in a git repository at one commit."""

    repo: str
    path: str
    commit: str
    commit_date: str  # ISO 8601


class FormItem(StrictModel):
    item_id: str
    field: str | None
    parent: str | None
    question: str
    has_answer: bool
    answers: list[Answer]
    lookup: bool
    cue: str | None


class ChecklistForm(StrictModel):
    version: str
    kind: Literal["author"]
    source: FormSource | None
    items: list[FormItem]


class ReviewerItem(StrictModel):
    """One question of the ARR reviewer checklist and the field that justifies its answer."""

    field: str
    question: str
    justification_field: str | None
    default: str | None  # the form's prefilled justification, kept for reference only
    order: int


class ReviewerForm(StrictModel):
    version: str
    kind: Literal["reviewer"]
    source: FormSource
    items: list[ReviewerItem]


class Declaration(StrictModel):
    """One answer by the authors. ``answer`` is ``None`` when the box was left empty."""

    item_id: str
    answer: Answer | None
    section: str | None = None
    justification: str | None = None
    warnings: list[str] = []


def _form_files() -> dict[str, str]:
    """Bundled form texts keyed by file stem, which is the form version."""
    return {
        entry.name.removesuffix(".json"): entry.read_text(encoding="utf-8")
        for entry in files("arrcheck.precheck").joinpath("forms").iterdir()
        if entry.name.endswith(".json")
    }


def _forms_of_kind(kind: str) -> dict[str, str]:
    """Bundled form texts of one ``kind``, keyed by version."""
    return {
        version: text
        for version, text in _form_files().items()
        if json.loads(text).get("kind") == kind
    }


def form_versions() -> tuple[str, ...]:
    """Sorted versions of every bundled author form."""
    return tuple(sorted(_forms_of_kind("author")))


def default_form_version() -> str:
    """The author form with the newest source commit date: the live OpenReview form."""
    forms = [ChecklistForm.model_validate_json(text) for text in _forms_of_kind("author").values()]
    return max(
        (form for form in forms if form.source is not None),
        key=lambda form: form.source.commit_date if form.source else "",
    ).version


def gate_ids(form: ChecklistForm) -> frozenset[str]:
    """IDs of items that are some item's parent."""
    return frozenset(item.parent for item in form.items if item.parent is not None)


def load_form(version: str | None = None) -> ChecklistForm:
    """Load a bundled form; ``None`` means ``default_form_version()``."""
    version = default_form_version() if version is None else version
    if version not in form_versions():
        raise ValueError(
            f"unknown checklist form {version!r}; use one of {', '.join(form_versions())}"
        )
    text = files("arrcheck.precheck").joinpath("forms", f"{version}.json").read_text(encoding="utf-8")
    return ChecklistForm.model_validate_json(text)


def load_reviewer_form(version: str | None = None) -> ReviewerForm:
    """Load a bundled reviewer form; ``None`` means the one with the newest commit date."""
    texts = _forms_of_kind("reviewer")
    if version is None:
        forms = [ReviewerForm.model_validate_json(text) for text in texts.values()]
        return max(forms, key=lambda form: form.source.commit_date)
    if version not in texts:
        raise ValueError(
            f"unknown reviewer checklist form {version!r}; use one of {', '.join(sorted(texts))}"
        )
    return ReviewerForm.model_validate_json(texts[version])


def checklist_form_version(path: Path) -> str:
    """The form a checklist file was filled on: the ACL 2026 subset for its PDFs."""
    if path.suffix.casefold() == ".pdf":
        try:
            _, _, version, _ = read_entries(path)
        except Exception as error:  # PyMuPDF raises its own types on a bad PDF
            raise ValueError(f"{path}: cannot read checklist PDF ({error})") from error
        if _SUBSET_MARKER in version:
            return "acl-2026-subset"
    return "arr-2026"


def declared_form_version(path: Path) -> str | None:
    """The form a checklist file says it was filled on, or ``None`` if a JSON file names none."""
    suffix = path.suffix.casefold()
    if suffix == ".pdf":
        return checklist_form_version(path)
    if suffix != ".json":
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: cannot read JSON ({error})") from error
    version = data.get("form") if isinstance(data, dict) else None
    return version if isinstance(version, str) else None


def parse_answer(text: str) -> Answer:
    try:
        return _ANSWERS[text.strip().casefold()]
    except KeyError:
        raise ValueError(f"unrecognised answer {text!r}; use yes, no or N/A") from None


def load_declarations(path: Path, form: ChecklistForm) -> list[Declaration]:
    """Read declarations from a ``.json`` file or a checklist ``.pdf``."""
    known = {item.item_id for item in form.items}
    if path.suffix.casefold() == ".json":
        declarations = _from_json(path)
    elif path.suffix.casefold() == ".pdf":
        declarations = _from_pdf(path)
    else:
        raise ValueError(f"{path}: expected a .json or .pdf file")
    for declaration in declarations:
        if declaration.item_id not in known:
            raise ValueError(f"{path}: item {declaration.item_id!r} is not in the {form.version} form")
    return declarations


def _from_json(path: Path) -> list[Declaration]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: cannot read JSON ({error})") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object keyed by item id")
    declarations = []
    for item_id, fields in data.items():
        if item_id == "form":
            continue
        if not isinstance(fields, dict) or "answer" not in fields:
            raise ValueError(f"{path}: item {item_id!r} needs an object with an 'answer'")
        try:
            declarations.append(
                Declaration(
                    item_id=item_id,
                    answer=parse_answer(str(fields["answer"])),
                    section=fields.get("section"),
                    justification=fields.get("justification"),
                )
            )
        except (ValueError, ValidationError) as error:
            raise ValueError(f"{path}: item {item_id!r}: {error}") from error
    return declarations


def _from_pdf(path: Path) -> list[Declaration]:
    try:
        entries, _, _, _ = read_entries(path)
    except Exception as error:  # PyMuPDF raises its own types on a bad PDF
        raise ValueError(f"{path}: cannot read checklist PDF ({error})") from error
    declarations = []
    for entry in entries:
        answer: Answer | None = entry.answer
        warnings = list(entry.warnings)
        if answer is Answer.UNPARSED and any(_UNANSWERED in w for w in warnings):
            answer = None
            warnings = [w for w in warnings if _UNANSWERED not in w]
        refs = find_section_refs(entry.response) if entry.response else []
        section = (
            entry.response[refs[0].start : max(r.end for r in refs)]
            if entry.response and refs
            else None
        )
        declarations.append(
            Declaration(
                item_id=entry.label,
                answer=answer,
                section=section,
                justification=entry.response or None,
                warnings=warnings,
            )
        )
    return declarations
