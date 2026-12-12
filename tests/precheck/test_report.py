import pytest
from pydantic import ValidationError

from arrcheck.precheck.report import (
    Finding,
    Location,
    Report,
    Severity,
    exit_code,
)


def _finding(sev: Severity, loc: bool = False) -> Finding:
    return Finding(
        check_id="x",
        severity=sev,
        title="t",
        detail="d",
        rule_url=None,
        locations=[Location(page=1)] if loc else [],
    )


def _report(findings: list[Finding]) -> Report:
    return Report(
        paper="p.pdf",
        source_sha256="0" * 64,
        tool_version="0.0.0",
        mode="author",
        length="long",
        findings=findings,
        runtime_s=0.5,
        network_calls=0,
    )


def test_exit_code():
    assert exit_code(_report([])) == 0
    assert exit_code(_report([_finding(Severity.CHECK)])) == 0
    assert exit_code(_report([_finding(Severity.OK), _finding(Severity.BLOCKING)])) == 2


def test_counts():
    r = _report(
        [_finding(Severity.CHECK), _finding(Severity.CHECK), _finding(Severity.OK)]
    )
    c = r.counts()
    assert c[Severity.CHECK] == 2
    assert c[Severity.OK] == 1
    assert c[Severity.BLOCKING] == 0
    assert c[Severity.NOT_CHECKED] == 0


def test_location_page_must_be_positive():
    with pytest.raises(ValidationError):
        Location(page=0)


def test_report_json_round_trip():
    loc = Location(page=2, bbox=(1.0, 2.0, 3.0, 4.0), quote="q")
    f = Finding(
        check_id="c",
        severity=Severity.BLOCKING,
        title="t",
        detail="d",
        rule_url="https://aclrollingreview.org/cfp",
        locations=[loc],
    )
    r = _report([f])
    assert Report.model_validate_json(r.model_dump_json()) == r


def _llm_report(llm: bool) -> Report:
    from arrcheck.local_llm import LLMRun
    from arrcheck.precheck.report import LLMSuggestion, Suggestion
    from arrcheck.refs.model import CitedRef, LLMOpinion, ReferenceResult, RefStatus

    sug = Suggestion(
        item_id="A1", question="q", guidance="g", mode="lookup", status="nothing_found",
        llm=LLMSuggestion(status="found", sections=["2"], locations=[Location(page=2)])
        if llm else None,
    )
    ref = ReferenceResult(
        ref=CitedRef(key="k", origin="bib", title="T"), status=RefStatus.NOT_FOUND,
        llm_opinion=LLMOpinion(label="likely_real", explanation="e") if llm else None,
    )
    r = _report([_finding(Severity.OK)])
    return r.model_copy(update={
        "suggestions": [sug], "references": [ref],
        "llm": LLMRun(model="m", base_url="http://localhost:1/v1", calls=1, failed=0)
        if llm else None,
    })


def test_report_json_without_llm_unchanged() -> None:
    from arrcheck.precheck.report import report_json

    r = _llm_report(llm=False)
    out = report_json(r)
    assert '"llm' not in out
    plain = Report.model_validate_json(out)
    assert plain.references and plain.sent is None
    assert '"sent"' not in out.split('"references"')[0]
    # The full report minus the LLM, sent-query and reviewer keys.
    old = r.model_dump(exclude={"sent", "llm", "reviewer"})
    for s in old["suggestions"]:
        s.pop("llm")
    for ref in old["references"]:
        ref.pop("llm_opinion")
    import json
    assert json.loads(out) == json.loads(json.dumps(old, default=str))


def test_report_json_with_llm_has_fields() -> None:
    from arrcheck.precheck.report import report_json

    out = report_json(_llm_report(llm=True))
    assert '"llm"' in out and '"llm_opinion"' in out
    assert Report.model_validate_json(out).llm is not None
