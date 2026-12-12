import pytest
from pydantic import ValidationError

from arrcheck.refs.model import (
    CitedRef,
    DiffItem,
    DiffKind,
    DiffStatus,
    FieldDiff,
    ReferenceResult,
    RefLocation,
    RefStatus,
    SentQuery,
    SourceRecord,
    TitleLevel,
)


def test_location_page_positive():
    with pytest.raises(ValidationError):
        RefLocation(page=0)


def test_result_json_round_trip():
    ref = CitedRef(
        key="devlin2019", origin="pdf", title="BERT", authors=["Jacob Devlin"],
        year=2019, location=RefLocation(page=3, bbox=(1.0, 2.0, 3.0, 4.0)),
    )
    rec = SourceRecord(source="dblp", identifier="x", title="BERT", authors=["Jacob Devlin"])
    result = ReferenceResult(
        ref=ref, status=RefStatus.PARTIAL_MINOR, versions=[rec], closest=rec,
        title_level=TitleLevel.L2,
        diffs=[FieldDiff(field="title", status=DiffStatus.minor,
                         items=[DiffItem(kind=DiffKind.word_removed, position=1, cited="a")])],
        sources_queried=["dblp"], source_errors={"arxiv": "timeout"},
        sent=[SentQuery(source="dblp", kind="title", query="BERT")],
    )
    assert ReferenceResult.model_validate_json(result.model_dump_json()) == result


def test_strict_rejects_unknown_field():
    with pytest.raises(ValidationError):
        CitedRef(key="k", origin="bib", bogus=1)
