"""Strict Pydantic v2 data contracts shared by the CheckARR modules.

All models forbid unknown fields and disable type coercion: malformed data is
rejected, never silently repaired.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

BBox = tuple[float, float, float, float]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=False)


class Answer(StrEnum):
    YES = "Yes"
    NO = "No"
    NA = "NA"
    UNPARSED = "Unparsed"


def _check_bbox(v: BBox) -> BBox:
    x0, y0, x1, y1 = v
    if x1 < x0 or y1 < y0:
        raise ValueError(f"degenerate bbox {v}")
    return v


class TextSpan(StrictModel):
    span_id: str = Field(min_length=1)
    page: Annotated[int, Field(ge=1)]
    section_id: str
    section_title: str
    text: str
    bbox: BBox
    reading_order: Annotated[int, Field(ge=0)]
    # Offsets in `text` where a line-end hyphen was dropped to rejoin a word
    # split across lines; it may have belonged to a compound ("weakly-supervised").
    hyphen_joins: list[int] = Field(default_factory=list)

    _bbox = field_validator("bbox")(_check_bbox)


class Section(StrictModel):
    section_id: str = Field(min_length=1)
    title: str
    level: Annotated[int, Field(ge=0)]
    start_page: Annotated[int, Field(ge=1)]
    span_ids: list[str]
    warnings: list[str] = Field(default_factory=list)


class ParsedManuscript(StrictModel):
    paper_id: str = Field(min_length=1)
    title: str
    num_pages: Annotated[int, Field(ge=1)]
    sections: list[Section]
    spans: list[TextSpan]
    parse_warnings: list[str] = Field(default_factory=list)
    source_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class EvidenceMatch(StrictModel):
    quote: str
    page: Annotated[int, Field(ge=1)] | None
    section_id: str | None
    bbox: BBox | None
    match_score: Annotated[float, Field(ge=0.0, le=1.0)]
    verified: bool
    span_ids: list[str]
