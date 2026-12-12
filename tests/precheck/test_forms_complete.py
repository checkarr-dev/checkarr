"""Every bundled checklist form is complete enough for suggestions."""

from __future__ import annotations

import pytest

from arrcheck.precheck import suggest
from arrcheck.precheck.form import form_versions, load_form


@pytest.mark.parametrize("version", form_versions())
def test_every_answered_item_has_a_cue(version: str) -> None:
    cues = suggest._cues()
    for item in load_form(version).items:
        if item.has_answer:
            assert item.cue is not None, item.item_id
            assert item.cue in cues, item.item_id
        if item.lookup:
            assert item.cue is not None, item.item_id
            assert cues[item.cue].keywords, item.item_id
            assert cues[item.cue].query, item.item_id
