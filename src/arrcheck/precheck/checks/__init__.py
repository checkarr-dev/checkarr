"""Pre-check rules. Every check returns at least one finding: one OK when it
passes, one NOT_CHECKED (saying what to supply) when its input is missing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from arrcheck.precheck.report import Finding

if TYPE_CHECKING:
    from arrcheck.precheck.form import ChecklistForm, Declaration
    from arrcheck.precheck.pdf_facts import PdfFacts
    from arrcheck.refs.model import CitedRef, ReferenceResult
    from arrcheck.schemas import ParsedManuscript


@dataclass(frozen=True)
class RefsInput:
    results: list[ReferenceResult]
    not_cited: list[CitedRef]
    # Set when the lookup itself crashed; results are then empty.
    error: str | None = None
    # False when only .bib files were checked: no reference has a PDF location.
    from_pdf: bool = True
    # False in reviewer mode: web-page references are then not verified.
    links_opened: bool = True


@dataclass(frozen=True)
class CheckInput:
    ms: ParsedManuscript
    facts: PdfFacts
    declarations: list[Declaration] | None
    form: ChecklistForm
    page_limit: int
    authors: list[str]
    references: RefsInput | None = None
    # False in reviewer mode, where links in references are never opened.
    links_opened: bool = True


Check = Callable[[CheckInput], list[Finding]]
