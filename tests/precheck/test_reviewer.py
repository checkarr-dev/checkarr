from __future__ import annotations

import re
from pathlib import Path

from arrcheck.pdf_parser import parse_manuscript
from arrcheck.precheck.form import ReviewerForm, ReviewerItem, load_reviewer_form
from arrcheck.precheck.report import Finding, Severity
from arrcheck.precheck.reviewer import reviewer_questions
from tests.precheck.conftest import build_pdf


def _f(check_id: str, severity: Severity, title: str = "t") -> Finding:
    return Finding(check_id=check_id, severity=severity, title=title, detail="d")


def _ms(tmp_path: Path, headings: dict[int, str] | None = None, pages: int = 3):
    pdf = build_pdf(tmp_path / "p.pdf", headings or {1: "1 Introduction"}, pages)
    return parse_manuscript(pdf, "p")


def _by_field(questions):
    return {q.field: q for q in questions}


def test_questions_in_form_order(tmp_path: Path) -> None:
    form = load_reviewer_form()
    qs = reviewer_questions(form, [], _ms(tmp_path))
    assert len(qs) == 9
    assert [q.field for q in qs] == [i.field for i in sorted(form.items, key=lambda i: i.order)]


def test_found_when_any_check(tmp_path: Path) -> None:
    findings = [_f("structure.page_limit", Severity.CHECK)]
    q = _by_field(reviewer_questions(load_reviewer_form(), findings, _ms(tmp_path)))["length"]
    assert q.status == "found"
    assert q.findings == findings


def test_nothing_found_lists_unchecked_parts(tmp_path: Path) -> None:
    findings = [
        _f("anon.metadata_author", Severity.OK),
        _f("anon.author_name", Severity.NOT_CHECKED, "Author names not checked"),
    ]
    q = _by_field(reviewer_questions(load_reviewer_form(), findings, _ms(tmp_path)))["anonymity"]
    assert q.status == "nothing_found"
    assert q.not_checked == ["Author names not checked"]


def test_crash_is_not_nothing_found(tmp_path: Path) -> None:
    findings = [_f("error.page_limit", Severity.NOT_CHECKED, "Check check_page_limit could not run")]
    q = _by_field(reviewer_questions(load_reviewer_form(), findings, _ms(tmp_path)))["length"]
    assert q.status == "not_checked"
    assert len(q.not_checked) == 1 and q.not_checked[0].endswith("(the check failed)")


def test_judgment_fields(tmp_path: Path) -> None:
    findings = [_f("anon.metadata_author", Severity.BLOCKING), _f("structure.page_limit", Severity.CHECK)]
    qs = _by_field(reviewer_questions(load_reviewer_form(), findings, _ms(tmp_path)))
    for field in ("appropriateness", "need_ethics_review", "other_issues"):
        assert qs[field].status == "your_judgment"
        assert qs[field].checked == "Your judgment: the PDF cannot answer this."


def test_ethics_pointers(tmp_path: Path) -> None:
    ms = _ms(tmp_path, {1: "1 Introduction", 3: "Ethics Statement"}, 3)
    q = _by_field(reviewer_questions(load_reviewer_form(), [], ms))["need_ethics_review"]
    assert 3 in [p.page for p in q.pointers]
    assert len(q.pointers) <= 4


def test_unmapped_field_not_checked(tmp_path: Path) -> None:
    form = load_reviewer_form()
    extra = ReviewerItem(field="newq", question="New?", justification_field=None, default="",
                         order=max(i.order for i in form.items) + 1)
    form = ReviewerForm(version=form.version, kind=form.kind, source=form.source, items=[*form.items, extra])
    q = _by_field(reviewer_questions(form, [], _ms(tmp_path)))["newq"]
    assert q.status == "not_checked"
    assert q.checked == "Not checked by CheckARR."


def test_no_yes_no_or_default_text(tmp_path: Path) -> None:
    form = load_reviewer_form()
    findings = [
        _f("anon.author_name", Severity.NOT_CHECKED, "Author names not checked"),
        _f("error.page_limit", Severity.NOT_CHECKED, "Check check_page_limit could not run"),
        _f("not_checked.fonts", Severity.NOT_CHECKED, "Fonts and margins"),
    ]
    defaults = {i.field: i.default for i in form.items}
    for q in reviewer_questions(form, findings, _ms(tmp_path)):
        for text in [q.checked, *q.not_checked]:
            if defaults[q.field]:
                assert defaults[q.field] not in text
            assert not re.search(r"\b(Yes|No)\b", text)
