"""Report model for the author pre-check."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field

from arrcheck.local_llm import LLMRun
from arrcheck.refs.model import ReferenceResult, SentQuery
from arrcheck.schemas import BBox, StrictModel

RULES: dict[str, str] = {
    "cfp": "https://aclrollingreview.org/cfp",
    "responsible_nlp": "https://aclrollingreview.org/responsibleNLPresearch/",
    "anonymity": "https://aclrollingreview.org/anonymity",
}


class Severity(StrEnum):
    BLOCKING = "BLOCKING"
    CHECK = "CHECK"
    OK = "OK"
    NOT_CHECKED = "NOT_CHECKED"


class Location(StrictModel):
    page: Annotated[int, Field(ge=1)]
    bbox: BBox | None = None
    quote: str | None = None


class Finding(StrictModel):
    check_id: str
    severity: Severity
    title: str
    detail: str
    rule_url: str | None = None
    locations: list[Location] = Field(default_factory=list)


class LLMSuggestion(StrictModel):
    """What the author's local LLM said about one checklist question."""

    status: Literal["found", "nothing_found", "not_grounded", "no_answer"]
    reason: str = ""
    sections: Annotated[list[str], Field(max_length=2)] = Field(default_factory=list)
    locations: Annotated[list[Location], Field(max_length=2)] = Field(default_factory=list)


class Suggestion(StrictModel):
    """Where the paper answers one checklist question; never a verdict of ``No``."""

    item_id: str
    question: str
    guidance: str
    mode: Literal["lookup", "author"]
    status: Literal["found", "nothing_found", "author"]
    sections: Annotated[list[str], Field(max_length=2)] = Field(default_factory=list)
    locations: Annotated[list[Location], Field(max_length=2)] = Field(default_factory=list)
    llm: LLMSuggestion | None = None


QuestionStatus = Literal["found", "nothing_found", "not_checked", "your_judgment"]


class ReviewerQuestion(StrictModel):
    """One question of the ARR reviewer checklist, with what CheckARR found for it."""

    field: str
    question: str
    status: QuestionStatus
    checked: str
    not_checked: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    pointers: Annotated[list[Location], Field(max_length=4)] = Field(default_factory=list)


class Report(StrictModel):
    paper: str
    source_sha256: str
    tool_version: str
    mode: Literal["author", "reviewer"]
    # None for a .bib-only reference check, which has no paper length.
    length: Literal["long", "short"] | None
    findings: list[Finding]
    runtime_s: float
    network_calls: int
    suggestions: list[Suggestion] = Field(default_factory=list)
    references: list[ReferenceResult] | None = None
    sent: list[SentQuery] | None = None
    # Set in reviewer mode only.
    reviewer: list[ReviewerQuestion] | None = None
    # Set only when a local LLM was used; see `arrcheck.local_llm`.
    llm: LLMRun | None = None

    def counts(self) -> dict[Severity, int]:
        out = {s: 0 for s in Severity}
        for f in self.findings:
            out[f.severity] += 1
        return out


def exit_code(report: Report) -> int:
    """2 if any finding is BLOCKING, else 0 (1 is reserved for tool errors).

    Always 0 in reviewer mode: a reviewer's findings are for their judgment."""
    if report.mode == "reviewer":
        return 0
    return 2 if any(f.severity is Severity.BLOCKING for f in report.findings) else 0


def report_json(report: Report) -> str:
    """The report as JSON, leaving out optional parts the run did not produce."""
    exclude: dict[str, Any] = {
        name: True for name in ("references", "sent", "reviewer") if getattr(report, name) is None
    }
    if report.llm is None:
        exclude["llm"] = True
        exclude["suggestions"] = {"__all__": {"llm"}}
        if report.references is not None:
            exclude["references"] = {"__all__": {"llm_opinion"}}
    return report.model_dump_json(indent=2, exclude=exclude)
