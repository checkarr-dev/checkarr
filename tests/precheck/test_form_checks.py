from __future__ import annotations

import pytest

from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.checks.form import check_form, form_findings
from arrcheck.precheck.form import Declaration, load_form
from arrcheck.precheck.report import Severity
from arrcheck.schemas import Answer
from tests.precheck.builders import make_facts, make_ms

FORM = load_form("arr-2026")
MS = make_ms([(s, f"Sec {s}", 1, ["text"]) for s in ("1", "2", "3", "4", "5", "A")])
ITEMS = [i.item_id for i in FORM.items if i.has_answer]


def _decls(**over: Declaration) -> list[Declaration]:
    """Every item answered Yes with a pointer, except those overridden."""
    out = {
        i: Declaration(
            item_id=i, answer=Answer.YES, section="Section 4", justification="Section 4"
        )
        for i in ITEMS
    }
    out.update(over)
    return list(out.values())


def _ids(findings, severity=None):
    return [f.check_id for f in findings if severity is None or f.severity is severity]


def _no(item: str, justification: str | None) -> Declaration:
    return Declaration(item_id=item, answer=Answer.NO, justification=justification)


def test_clean_form_has_ok_and_no_issues() -> None:
    # one No keeps all_yes from firing
    findings = form_findings(
        _decls(A1=_no("A1", "We did not use any such data here.")), FORM, MS
    )
    assert [f.severity for f in findings] == [Severity.OK]


def test_unanswered_blocking() -> None:
    d = _decls(A1=Declaration(item_id="A1", answer=None))
    findings = form_findings(d, FORM, MS)
    hit = [f for f in findings if f.check_id == "form.unanswered"]
    assert len(hit) == 1 and hit[0].severity is Severity.BLOCKING
    assert "A1" in hit[0].detail and hit[0].locations == []


def test_missing_item_blocking() -> None:
    d = [x for x in _decls() if x.item_id != "D3"]
    hit = [f for f in form_findings(d, FORM, MS) if f.check_id == "form.unanswered"]
    assert len(hit) == 1 and "D3" in hit[0].detail


def test_header_without_answer_box_never_unanswered() -> None:
    form = FORM.model_copy(
        update={
            "items": [
                i.model_copy(update={"has_answer": False}) if i.item_id == "A" else i
                for i in FORM.items
            ]
        }
    )
    d = [x for x in _decls() if x.item_id != "A"]
    assert "form.unanswered" not in _ids(form_findings(d, form, MS))


def test_unparsed_not_checked() -> None:
    d = _decls(A1=Declaration(item_id="A1", answer=Answer.UNPARSED))
    findings = form_findings(d, FORM, MS)
    hit = [f for f in findings if f.severity is Severity.NOT_CHECKED]
    assert len(hit) == 1 and "could not read the mark" in hit[0].detail
    assert "form.unanswered" not in _ids(findings)


def test_yes_without_pointer() -> None:
    d = _decls(
        A1=Declaration(item_id="A1", answer=Answer.YES, justification="We did it.")
    )
    hit = [
        f
        for f in form_findings(d, FORM, MS)
        if f.check_id == "form.yes_without_pointer"
    ]
    assert len(hit) == 1 and hit[0].severity is Severity.CHECK and "A1" in hit[0].detail


def test_gate_item_yes_without_pointer_ok() -> None:
    d = _decls(**{g: Declaration(item_id=g, answer=Answer.YES) for g in "BCDE"})
    assert "form.yes_without_pointer" not in _ids(form_findings(d, FORM, MS))


def test_top_level_item_a_yes_without_pointer_ok_while_child_still_flags() -> None:
    d_top = _decls(A=Declaration(item_id="A", answer=Answer.YES))
    assert "form.yes_without_pointer" not in _ids(form_findings(d_top, FORM, MS))

    d_child = _decls(
        A=Declaration(item_id="A", answer=Answer.YES),
        A1=Declaration(item_id="A1", answer=Answer.YES),
    )
    hits = [
        f
        for f in form_findings(d_child, FORM, MS)
        if f.check_id == "form.yes_without_pointer"
    ]
    assert len(hits) == 1 and "A1" in hits[0].detail


def test_broken_pointer() -> None:
    bad = Declaration(item_id="A1", answer=Answer.YES, section="Section 7")
    hit = [
        f
        for f in form_findings(_decls(A1=bad), FORM, MS)
        if f.check_id == "form.broken_pointer"
    ]
    assert (
        len(hit) == 1
        and hit[0].severity is Severity.CHECK
        and "Section 7" in hit[0].detail
    )
    assert "form.broken_pointer" not in _ids(form_findings(_decls(), FORM, MS))


def test_no_manuscript_skips_broken_pointer() -> None:
    bad = Declaration(item_id="A1", answer=Answer.YES, section="Section 7")
    findings = form_findings(_decls(A1=bad), FORM, None)
    assert "form.broken_pointer" not in _ids(findings)


def test_stub_justification() -> None:
    for text in ("N/A", "no.", None, "see above"):
        hit = form_findings(_decls(D1=_no("D1", text)), FORM, MS)
        assert "form.stub_justification" in _ids(hit), text
    ok = form_findings(
        _decls(D1=_no("D1", "We did not use human annotators.")), FORM, MS
    )
    assert "form.stub_justification" not in _ids(ok)


def test_all_yes() -> None:
    assert "form.all_yes" in _ids(form_findings(_decls(), FORM, MS))


def test_parent_child() -> None:
    d = _decls(D=_no("D", "We used no human participants at all."))
    hit = [f for f in form_findings(d, FORM, MS) if f.check_id == "form.parent_child"]
    assert hit and all(f.severity is Severity.CHECK for f in hit)
    assert "D1" in hit[0].detail


def test_no_checklist_not_checked() -> None:
    findings = form_findings(None, FORM, MS)
    assert [f.severity for f in findings] == [Severity.NOT_CHECKED]
    assert "--checklist" in findings[0].detail


def test_check_form_wraps() -> None:
    inp = CheckInput(
        ms=MS,
        facts=make_facts(),
        declarations=None,
        form=FORM,
        page_limit=8,
        authors=[],
    )
    assert check_form(inp)[0].severity is Severity.NOT_CHECKED


def _stub_ids(d):
    return _ids(form_findings(d, FORM, MS))


def test_stub_no_on_child_under_yes_gate_fires() -> None:
    hit = [
        f
        for f in form_findings(_decls(D1=_no("D1", "")), FORM, MS)
        if f.check_id == "form.stub_justification"
    ]
    assert len(hit) == 1 and hit[0].severity is Severity.CHECK
    assert hit[0].title == "No without a real justification"


def test_stub_na_never_fires() -> None:
    na = Declaration(item_id="D1", answer=Answer.NA, justification="")
    assert "form.stub_justification" not in _stub_ids(_decls(D1=na))


def test_stub_top_level_gate_no_exempt() -> None:
    assert "form.stub_justification" not in _stub_ids(_decls(D=_no("D", "")))


def test_stub_child_of_no_gate_exempt() -> None:
    d = _decls(D=_no("D", "We used no human participants at all."), D1=_no("D1", ""))
    assert "form.stub_justification" not in _stub_ids(d)


def test_yes_with_named_section_pointer_ok() -> None:
    d = _decls(
        A1=Declaration(item_id="A1", answer=Answer.YES, justification="in our discussion")
    )
    assert "form.yes_without_pointer" not in _stub_ids(d)


def test_yes_with_vague_pointer_still_fires() -> None:
    d = _decls(
        A1=Declaration(item_id="A1", answer=Answer.YES, justification="we did this")
    )
    assert "form.yes_without_pointer" in _stub_ids(d)


def test_yes_on_e1_inline_description_ok() -> None:
    d = _decls(
        E1=Declaration(
            item_id="E1", answer=Answer.YES, justification="We used ChatGPT for grammar"
        )
    )
    assert "form.yes_without_pointer" not in _stub_ids(d)


def _parent_child_details(d) -> list[str]:
    return [f.detail for f in form_findings(d, FORM, MS) if f.check_id == "form.parent_child"]


@pytest.mark.parametrize("child", ["D3", "D4"])
def test_parent_child_exempts_consent_and_ethics_review(child: str) -> None:
    d = _decls(D=_no("D", "We used no human participants at all."))
    assert not any(f"Item {child} " in x for x in _parent_child_details(d))


def test_parent_child_still_fires_for_d1_under_d_no() -> None:
    d = _decls(D=_no("D", "We used no human participants at all."))
    assert any("Item D1 " in x for x in _parent_child_details(d))


def test_parent_child_still_fires_for_c2_under_c_no() -> None:
    d = _decls(C=_no("C", "We ran no experiments at all here."))
    assert any("Item C2 " in x for x in _parent_child_details(d))


LIVE = load_form("arr-2026-10")
LIVE_ITEMS = [i.item_id for i in LIVE.items if i.has_answer]


def _live(**over: Declaration) -> list[Declaration]:
    out = {
        i: Declaration(item_id=i, answer=Answer.YES, section="Section 4", justification="Section 4")
        for i in LIVE_ITEMS
    }
    out.update(over)
    return list(out.values())


def test_a1_without_parent_is_pointer_checked() -> None:
    decl = Declaration(item_id="A1", answer=Answer.YES, justification="We discuss this.")
    findings = form_findings(_live(A1=decl), LIVE, MS)
    assert "form.yes_without_pointer" in _ids(findings)


def test_a1_no_with_stub_is_flagged() -> None:
    findings = form_findings(_live(A1=_no("A1", "N/A")), LIVE, MS)
    assert "form.stub_justification" in _ids(findings)


def test_gates_do_not_count_for_all_yes() -> None:
    findings = form_findings(_live(D=_no("D", "No human participants were involved.")), LIVE, MS)
    assert "form.all_yes" in _ids(findings)


def test_na_on_yes_no_item_is_invalid() -> None:
    findings = form_findings(_live(B=Declaration(item_id="B", answer=Answer.NA)), LIVE, MS)
    hits = [f for f in findings if f.check_id == "form.invalid_answer"]
    assert len(hits) == 1
    assert hits[0].severity is Severity.CHECK
    assert hits[0].title == "Answer not allowed for this item"
    assert hits[0].detail == "Item B is answered N/A but allows only Yes, No."
