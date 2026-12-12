"""The ARR form, answer spellings and declaration loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arrcheck.precheck import form as form_module
from arrcheck.precheck.form import (
    ChecklistForm,
    Declaration,
    load_declarations,
    checklist_form_version,
    form_versions,
    load_form,
    load_reviewer_form,
    parse_answer,
)
from arrcheck.schemas import Answer

FIXTURE = Path(__file__).parent.parent / "fixtures" / "2026.acl-long.529.checklist.pdf"


def test_form_ids_and_parents() -> None:
    form = load_form("arr-2026")
    ids = {i.item_id: i for i in form.items}
    for wanted in ("A1", "B6", "D1", "E1"):
        assert wanted in ids
    assert ids["D1"].parent == "D"
    assert all(i.parent is None or i.parent in ids for i in form.items)
    assert form.version == "arr-2026"


def test_form_ships_as_package_data() -> None:
    from importlib.resources import files

    text = files("arrcheck.precheck").joinpath("forms/arr-2026.json").read_text("utf-8")
    assert ChecklistForm.model_validate_json(text) == load_form("arr-2026")


def test_old_forms_have_no_source_and_all_answers() -> None:
    for version in ("arr-2026", "acl-2026-subset"):
        form = load_form(version)
        assert form.source is None
        for item in form.items:
            assert item.field is None
            assert item.answers == [Answer.YES, Answer.NO, Answer.NA]


def test_form_versions_lists_bundled_files() -> None:
    assert {"arr-2026", "acl-2026-subset"} <= set(form_versions())


def test_live_forms_are_bundled() -> None:
    assert "arr-2026-10" in form_versions()
    assert "arr-reviewer-2026-10" not in form_versions()
    reviewer = load_reviewer_form()
    assert reviewer.version == "arr-reviewer-2026-10"
    assert reviewer.kind == "reviewer"
    assert reviewer.source.commit == "53d0eb6c3c1676828649718353ce078a38209e09"
    assert load_reviewer_form("arr-reviewer-2026-10") == reviewer
    with pytest.raises(ValueError):
        load_reviewer_form("arr-2026")


LOOKUP = {"A1", "A2", "B2", "B6", "C1", "C2", "C3", "C4", "D1", "D2", "D3", "D5"}
SUBSET_IDS = ["A", "A1", "A2", "B", "B4", "B6", "C", "C2", "C3", "D", "D1", "D2", "D3", "D4", "E", "E1"]


def test_full_form_items() -> None:
    form = load_form("arr-2026")
    assert [i.item_id for i in form.items] == [
        "A", "A1", "A2", "B", "B1", "B2", "B3", "B4", "B5", "B6", "C", "C1", "C2", "C3",
        "C4", "D", "D1", "D2", "D3", "D4", "D5", "E", "E1",
    ]  # fmt: skip
    answered = {i.item_id for i in form.items if i.has_answer}
    assert answered == {i.item_id for i in form.items} - {"A"}
    assert {i.item_id for i in form.items if i.lookup} == LOOKUP
    assert form.items[-1].question == (
        "If you used any AI assistants, did you include information about your use?"
    )


def test_subset_form_unchanged() -> None:
    form = load_form("acl-2026-subset")
    assert form.version == "acl-2026-subset"
    assert [i.item_id for i in form.items] == SUBSET_IDS
    assert {i.item_id for i in form.items if i.lookup} == {
        "A1", "A2", "B6", "C2", "C3", "D1", "D2", "D3"
    }  # fmt: skip


def test_unknown_form_version() -> None:
    with pytest.raises(ValueError):
        load_form("x")


def test_pdf_fixture_selects_subset(tmp_path: Path) -> None:
    assert checklist_form_version(FIXTURE) == "acl-2026-subset"
    assert checklist_form_version(tmp_path / "decl.json") == "arr-2026"


def test_subset_pdf_has_no_missing_items() -> None:
    from arrcheck.precheck.checks.form import form_findings

    form = load_form(checklist_form_version(FIXTURE))
    findings = form_findings(load_declarations(FIXTURE, form), form, None)
    assert "form.unanswered" not in {f.check_id for f in findings}


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("yes", Answer.YES),
        ("Yes", Answer.YES),
        ("YES", Answer.YES),
        ("no", Answer.NO),
        ("N/A", Answer.NA),
        ("n/a", Answer.NA),
        ("NA", Answer.NA),
        ("na", Answer.NA),
    ],
)
def test_parse_answer_spellings(text: str, answer: Answer) -> None:
    assert parse_answer(text) is answer


def test_parse_answer_rejects_other_words() -> None:
    with pytest.raises(ValueError, match="maybe"):
        parse_answer("maybe")


def test_load_json_declarations(tmp_path: Path) -> None:
    path = tmp_path / "decl.json"
    path.write_text(
        json.dumps(
            {
                "B6": {"answer": "yes", "section": "Section 4"},
                "D1": {"answer": "N/A", "justification": "no annotators"},
            }
        )
    )
    assert load_declarations(path, load_form("arr-2026")) == [
        Declaration(item_id="B6", answer=Answer.YES, section="Section 4", justification=None),
        Declaration(item_id="D1", answer=Answer.NA, section=None, justification="no annotators"),
    ]


def test_load_json_uppercase_suffix(tmp_path: Path) -> None:
    path = tmp_path / "X.JSON"
    path.write_text(json.dumps({"B6": {"answer": "yes"}}))
    assert load_declarations(path, load_form("arr-2026")) == [
        Declaration(item_id="B6", answer=Answer.YES, section=None, justification=None)
    ]


def test_load_json_unknown_id(tmp_path: Path) -> None:
    path = tmp_path / "decl.json"
    path.write_text(json.dumps({"Z9": {"answer": "yes"}}))
    with pytest.raises(ValueError, match="item 'Z9' is not in the arr-2026 form"):
        load_declarations(path, load_form("arr-2026"))


def test_load_json_bad_answer_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "decl.json"
    path.write_text(json.dumps({"B6": {"answer": "maybe"}}))
    with pytest.raises(ValueError, match="decl.json"):
        load_declarations(path, load_form("arr-2026"))


def test_load_checklist_pdf_fixture() -> None:
    form = load_form("acl-2026-subset")
    declarations = load_declarations(FIXTURE, form)
    ids = {i.item_id for i in form.items}
    assert declarations
    assert all(d.item_id in ids for d in declarations)
    by_id = {d.item_id: d for d in declarations}
    assert by_id["A1"].answer is Answer.YES
    assert by_id["A1"].justification == "This paper has a Limitations section."
    assert by_id["A1"].section == "Limitations section"
    assert by_id["B6"].section == "A.1 & A.2"
    assert by_id["D1"].answer is Answer.NA


def test_unanswered_box_maps_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from arrcheck.checklist_parser import ChecklistEntry

    def entry(label: str, answer: Answer, warning: str) -> ChecklistEntry:
        return ChecklistEntry(label, answer, "q", None, "", (warning,) if warning else ())

    entries = [
        entry("A1", Answer.UNPARSED, "A1: checkbox left unanswered (no mark inside the box)"),
        entry("A2", Answer.UNPARSED, "A2: 2 checkboxes on the label line"),
        entry("B6", Answer.YES, ""),
    ]
    monkeypatch.setattr(form_module, "read_entries", lambda path: (entries, 0, "v", []))
    by_id = {d.item_id: d for d in load_declarations(FIXTURE, load_form("acl-2026-subset"))}
    assert by_id["A1"].answer is None
    assert by_id["A2"].answer is Answer.UNPARSED
    assert by_id["A2"].warnings == ["A2: 2 checkboxes on the label line"]
    assert by_id["B6"].answer is Answer.YES


def test_load_declarations_rejects_other_suffixes(tmp_path: Path) -> None:
    path = tmp_path / "decl.txt"
    path.write_text("x")
    with pytest.raises(ValueError, match="decl.txt"):
        load_declarations(path, load_form("arr-2026"))


@pytest.mark.parametrize("name", ["checklist.pdf", "CHECKLIST.PDF"])
def test_load_checklist_pdf_with_ordinary_name(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(FIXTURE.read_bytes())
    by_id = {d.item_id: d for d in load_declarations(path, load_form("acl-2026-subset"))}
    assert by_id["A1"].answer is Answer.YES


def test_default_form_is_newest_sourced() -> None:
    assert load_form().version == "arr-2026-10"
