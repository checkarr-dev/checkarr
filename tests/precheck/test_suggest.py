"""Checklist suggestions: find the passage that answers each looked-up question."""

from __future__ import annotations

from pathlib import Path

import pytest

from arrcheck.precheck import run as run_module
from arrcheck.precheck.form import load_form
from arrcheck.precheck.report import Severity
from arrcheck.precheck.suggest import (
    human_participant_mentions,
    participant_findings,
    section_label,
    suggest,
)
from tests.precheck.builders import make_ms

FORM = load_form("arr-2026")
AUTHOR_IDS = {"B", "C", "D", "E", "B1", "B3", "B4", "B5", "D4", "E1"}
LOOKUP_IDS = {"A1", "A2", "B2", "B6", "C1", "C2", "C3", "C4", "D1", "D2", "D3", "D5"}


def _by_id(ms):
    return {s.item_id: s for s in suggest(ms, FORM)}


def test_found_with_section_label() -> None:
    ms = make_ms(
        [("4.1", "Training", 5, ["We use a learning rate of 2e-5 and batch size 32."])]
    )
    c2 = _by_id(ms)["C2"]
    assert c2.status == "found"
    assert c2.mode == "lookup"
    assert c2.sections == ["Section 4.1"]
    assert c2.locations[0].page == 5
    assert "learning rate" in (c2.locations[0].quote or "")


def test_title_cue_counts() -> None:
    ms = make_ms([("limitations", "Limitations", 9, ["Our study covers only six languages."])])
    a1 = _by_id(ms)["A1"]
    assert a1.status == "found"
    assert a1.sections == ["Limitations"]


def test_nothing_found() -> None:
    ms = make_ms([("1", "Introduction", 1, ["This paper studies sentiment in tweets."])])
    c1 = _by_id(ms)["C1"]
    assert c1.status == "nothing_found"
    assert c1.locations == []
    assert c1.sections == []


def test_references_never_evidence() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["This paper studies sentiment in tweets."]),
            ("references", "References", 9, ["Smith. 2020. The MIT License and data."]),
        ]
    )
    assert _by_id(ms)["B2"].status == "nothing_found"


def test_author_items() -> None:
    ms = make_ms([("1", "Introduction", 1, ["We used ChatGPT and annotators."])])
    by_id = _by_id(ms)
    for item_id in AUTHOR_IDS:
        s = by_id[item_id]
        assert (s.mode, s.status) == ("author", "author")
        assert s.guidance
        assert s.locations == [] and s.sections == []


def test_one_suggestion_per_answerable_item_in_form_order() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Hello world text here."])])
    ids = [s.item_id for s in suggest(ms, FORM)]
    assert ids == [i.item_id for i in FORM.items if i.has_answer]
    assert set(ids) == AUTHOR_IDS | LOOKUP_IDS


def test_appendix_label() -> None:
    ms = make_ms(
        [("B.2", "Hyperparameters", 14, ["We set the learning rate to 1e-4 for all runs."])]
    )
    assert _by_id(ms)["C2"].sections == ["Appendix B.2"]


@pytest.mark.parametrize(
    ("section_id", "title", "label"),
    [
        ("4.1", "Training", "Section 4.1"),
        ("3", "Method", "Section 3"),
        ("A", "Prompts", "Appendix A"),
        ("A.2", "Prompts", "Appendix A.2"),
        ("limitations", "Limitations", "Limitations"),
        ("ethical-considerations", "Ethical Considerations", "Ethical Considerations"),
    ],
)
def test_section_label(section_id: str, title: str, label: str) -> None:
    assert section_label(section_id, title) == label


def test_empty_manuscript() -> None:
    ms = make_ms([])
    by_id = _by_id(ms)
    for item_id in LOOKUP_IDS:
        assert by_id[item_id].status == "nothing_found"


def test_participants_missing() -> None:
    text = "Three annotators labeled each example following our guidelines."
    ms = make_ms([("3", "Data", 3, [text])])
    mentions = human_participant_mentions(ms)
    assert len(mentions) == 1
    findings = participant_findings(suggest(ms, FORM), mentions, FORM)
    assert len(findings) == 1
    f = findings[0]
    assert f.check_id == "suggest.participants_missing"
    assert f.severity is Severity.CHECK
    assert "D2" in f.detail
    assert f.locations[0].page == 3

    related = make_ms([("2", "Related Work", 2, [text])])
    mentions = human_participant_mentions(related)
    assert mentions == []
    assert participant_findings(suggest(related, FORM), mentions, FORM) == []


def test_never_no() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["We release code under the MIT License."]),
            ("4", "Experiments", 4, ["We trained on 8 A100 GPUs for 100 GPU hours."]),
            ("limitations", "Limitations", 9, ["Our study covers only six languages."]),
        ]
    )
    statuses = {s.status for s in suggest(ms, FORM)}
    assert statuses <= {"found", "nothing_found", "author"}
    assert "found" in statuses and "nothing_found" in statuses


@pytest.mark.parametrize("abbreviation", ["et al.", "Fig.", "Sec.", "e.g.", "i.e.", "vs.", "Eq.", "Tab."])
def test_abbreviations_do_not_end_the_quote(abbreviation: str) -> None:
    sentence = f"Following Smith {abbreviation} 3 we set the learning rate to 2e-5."
    ms = make_ms([("4", "Training", 4, [f"We train a model. {sentence} It converges."])])
    assert _by_id(ms)["C2"].locations[0].quote == sentence


def test_subset_form_gets_a_suggestion_per_answerable_item() -> None:
    subset = load_form("acl-2026-subset")
    ms = make_ms([("limitations", "Limitations", 9, ["Our study covers only six languages."])])
    assert [s.item_id for s in suggest(ms, subset)] == [
        i.item_id for i in subset.items if i.has_answer
    ]


def test_engine_crash_becomes_not_checked(long_pdf: Path, monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("kaput")

    monkeypatch.setattr(run_module, "suggest", boom)
    report = run_module.run_precheck(long_pdf)
    assert report.suggestions == []
    errors = [f for f in report.findings if f.check_id == "error.suggest"]
    assert len(errors) == 1 and errors[0].severity is Severity.NOT_CHECKED


def test_run_precheck_adds_suggestions(long_pdf: Path) -> None:
    report = run_module.run_precheck(long_pdf)
    assert [s.item_id for s in report.suggestions] == [
        i.item_id for i in load_form().items if i.has_answer
    ]


def test_cue_keys_are_meaning_names() -> None:
    arr = {i.item_id: i for i in load_form("arr-2026").items}
    assert arr["A1"].cue == "limitations"
    assert arr["A2"].cue == "risks"
    subset = {i.item_id: i for i in load_form("acl-2026-subset").items}
    assert subset["D"].cue == "participants"


def test_live_form_finds_pii_mitigation() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["This paper studies sentiment in tweets."]),
            (
                "3",
                "Data",
                3,
                ["We removed all personally identifiable information before release."],
            ),
        ]
    )
    by_id = {s.item_id: s for s in suggest(ms, load_form("arr-2026-10"))}
    assert by_id["B3"].status == "found"
    assert by_id["B3"].sections == ["Section 3"]


def test_exempt_needs_an_ethics_word_near_it() -> None:
    form = load_form("arr-2026-10")

    def d4(text: str) -> str:
        ms = make_ms([("3", "Data", 3, [text])])
        return {s.item_id: s for s in suggest(ms, form)}["D4"].status

    assert d4("Appendices are exempt from the page limit.") == "nothing_found"
    assert d4("The study was found exempt by our institutional board.") == "found"
