from __future__ import annotations

from pathlib import Path

import pytest

from arrcheck.precheck.form import FormSource
from arrcheck.schemas import Answer
from scripts import update_forms as mod

SOURCE_TEXT = (Path(__file__).resolve().parent / "fixtures" / "arr_content.py.txt").read_text(
    encoding="utf-8"
)
SOURCE = FormSource(
    repo="openreview/openreview-py",
    path="openreview/stages/arr_content.py",
    commit="53d0eb6c3c1676828649718353ce078a38209e09",
    commit_date="2026-12-11T03:20:22Z",
)


def _author():
    author, _ = mod.extract_dicts(SOURCE_TEXT)
    return mod.build_author_form(author, "arr-2026-10", SOURCE)


def test_extract_dicts_reads_both_forms() -> None:
    author, reviewer = mod.extract_dicts(SOURCE_TEXT)
    assert len(author) == 38
    assert len(reviewer) == 17


def test_extract_dicts_rejects_non_literal() -> None:
    start = SOURCE_TEXT.index("arr_reviewer_checklist = {")
    end = SOURCE_TEXT.index("\n}\n", start) + 2
    text = (
        SOURCE_TEXT[:start]
        + SOURCE_TEXT[start:end].replace(
            "arr_reviewer_checklist = {", "arr_reviewer_checklist = dict(**{", 1
        )
        + ")"
        + SOURCE_TEXT[end:]
    )
    with pytest.raises(SystemExit, match="arr_reviewer_checklist is not a literal dict"):
        mod.extract_dicts(text)
    missing = SOURCE_TEXT.replace("arr_reviewer_checklist = {", "renamed_checklist = {", 1)
    with pytest.raises(SystemExit, match="arr_reviewer_checklist is missing"):
        mod.extract_dicts(missing)


def test_build_author_form() -> None:
    form = _author()
    assert form.kind == "author"
    assert form.source == SOURCE
    ids = {i.item_id: i for i in form.items}
    assert [i.item_id for i in form.items] == [
        "A1", "B", "B1", "B2", "B3", "B4", "B5", "B6", "C", "C1", "C2", "C3", "C4",
        "D", "D1", "D2", "D3", "D4", "D5", "E", "E1",
    ]  # fmt: skip
    assert ids["A1"].field == "A1_potential_risks"
    assert ids["A1"].parent is None
    assert ids["B"].answers == [Answer.YES, Answer.NO]
    assert ids["B1"].answers == [Answer.YES, Answer.NO, Answer.NA]
    assert ids["D1"].parent == "D"
    assert ids["A1"].question.startswith(
        "Did you discuss any potential ethical, societal or environmental risks"
    )
    assert all(i.has_answer and not i.lookup and i.cue is None for i in form.items)


def test_build_reviewer_form() -> None:
    _, reviewer = mod.extract_dicts(SOURCE_TEXT)
    form = mod.build_reviewer_form(reviewer, "arr-reviewer-2026-10", SOURCE)
    assert form.kind == "reviewer"
    assert [i.field for i in form.items] == [
        "appropriateness", "formatting", "length", "anonymity", "limitations",
        "overall_level", "responsible_checklist", "need_ethics_review", "other_issues",
    ]  # fmt: skip
    items = {i.field: i for i in form.items}
    assert items["responsible_checklist"].justification_field == (
        "potential_violation_justification"
    )
    assert items["formatting"].default == "N/A - this paper is properly formatted."
    assert items["other_issues"].justification_field is None
    assert items["other_issues"].default is None


def test_build_reviewer_form_unpaired_question_fails() -> None:
    _, reviewer = mod.extract_dicts(SOURCE_TEXT)
    reviewer["newq"] = {
        "value": {"param": {"input": "radio", "enum": ["Yes", "No"], "type": "string"}},
        "description": "A new question?",
        "order": 18,
    }
    with pytest.raises(SystemExit, match="no justification field for newq"):
        mod.build_reviewer_form(reviewer, "arr-reviewer-x", SOURCE)


def test_carry_cues_keeps_only_unchanged() -> None:
    old = _author()
    old.items[0].cue = "risks"
    old.items[0].lookup = True
    old.items[1].cue = "artifacts"
    new = _author()
    new.items[0].question = "Did you discuss the risks?"
    carried, needs = mod.carry_cues(old, new)
    by_id = {i.item_id: i for i in carried.items}
    assert by_id["A1"].cue is None
    assert by_id["A1"].lookup is False
    assert by_id["B"].cue == "artifacts"
    assert "A1" in needs
    assert "B" not in needs


def test_carry_cues_from_unsourced_form_needs_every_item() -> None:
    from arrcheck.precheck.form import load_form

    new = _author()
    carried, needs = mod.carry_cues(load_form("arr-2026"), new)
    assert needs == [i.item_id for i in new.items]
    assert all(i.cue is None for i in carried.items)


def test_diff_forms_reports_reworded_and_reused_ids() -> None:
    old = _author()
    new = _author()
    assert mod.diff_forms(old, new) == []
    new.items[0].question = "Did you discuss any potential risks of your work?"
    b3 = next(i for i in new.items if i.item_id == "B3")
    b3.field = "B3_new_field"
    lines = mod.diff_forms(old, new)
    text = "\n".join(lines)
    assert "A1_potential_risks" in text and "reworded" in text
    assert "added: B3_new_field" in text
    assert "removed: B3_data_contains_personally_identifying_info" in text
    assert "B3 now names B3_new_field (was B3_data_contains_personally_identifying_info)" in text


def test_diff_forms_by_item_id_against_unsourced_form() -> None:
    from arrcheck.precheck.form import load_form

    lines = mod.diff_forms(load_form("arr-2026"), _author())
    text = "\n".join(lines)
    assert "removed: A2" in text
    assert "A1" in text and "reworded" in text


def _offline(monkeypatch: pytest.MonkeyPatch, forms_dir: Path) -> None:
    monkeypatch.setattr(mod, "_fetch", lambda ref: (SOURCE_TEXT, SOURCE))
    monkeypatch.setattr(mod, "FORMS_DIR", forms_dir)


def test_main_with_no_bundled_form_writes_both(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _offline(monkeypatch, tmp_path)
    assert mod.main(["--version", "arr-2026-10"]) == 0
    assert sorted(p.name for p in tmp_path.glob("*.json")) == [
        "arr-2026-10.json", "arr-reviewer-2026-10.json",
    ]  # fmt: skip


def test_main_refuses_to_overwrite_without_force(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _offline(monkeypatch, tmp_path)
    existing = tmp_path / "arr-2026-10.json"
    existing.write_text('{"kind": "hand-made"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="arr-2026-10.json already exist.*--force"):
        mod.main(["--version", "arr-2026-10"])
    assert existing.read_text(encoding="utf-8") == '{"kind": "hand-made"}'
    assert not (tmp_path / "arr-reviewer-2026-10.json").exists()
    assert mod.main(["--version", "arr-2026-10", "--force"]) == 0
    assert '"kind": "author"' in existing.read_text(encoding="utf-8")
