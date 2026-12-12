"""Checks on the committed static report gallery in ``gallery/``."""

from __future__ import annotations

import json
import re
from html import unescape
from pathlib import Path

import pytest

from arrcheck.brand import icon_uri

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / "gallery"
INDEX = GALLERY / "index.html"


@pytest.fixture(scope="module")
def index() -> str:
    assert INDEX.is_file(), "gallery/index.html is missing"
    return INDEX.read_text(encoding="utf-8")


def _cards(index: str) -> list[str]:
    cards = re.findall(r'<article class="card">(.*?)</article>', index, re.S)
    assert cards
    return cards


def _report_link(card: str) -> str:
    links = re.findall(r'href="(reports/[^"]+\.html)"', card)
    assert len(links) == 1
    return links[0]


def test_index_has_no_external_assets(index: str) -> None:
    assert "<script src=" not in index
    assert not re.search(r'<link[^>]+rel="stylesheet"[^>]+href="http', index)
    assert "@import" not in index and "url(http" not in index


def test_index_embeds_owl_in_tab_and_heading(index: str) -> None:
    icon = icon_uri()
    assert f'<link rel="icon" type="image/png" href="{icon}">' in index
    assert f'<h1><img src="{icon}" alt="">CheckARR example reports</h1>' in index


def test_index_has_no_leftover_draft_text(index: str) -> None:
    for term in ("PR #", "TODO", "FIXME"):
        assert term not in index


def test_index_shows_install_commands(index: str) -> None:
    text = unescape(index)
    assert 'uvx --from git+https://github.com/checkarr-dev/checkarr checkarr paper.pdf --authors "Jane Doe, Li Wei"' in text
    assert 'uvx --from "checkarr[ui] @ git+https://github.com/checkarr-dev/checkarr" checkarr serve' in text
    assert "CC BY 4.0" in index


def test_every_linked_report_exists_and_is_a_report(index: str) -> None:
    links = set(re.findall(r'href="(reports/[^"]+)"', index))
    assert len(links) == 5
    for link in links:
        page = GALLERY / link
        assert page.is_file(), link
        html = page.read_text(encoding="utf-8")
        assert "CheckARR" in html
        assert f'<h1><img src="{icon_uri()}"' in html
        assert "data:image/png;base64," in html.split("</h1>", 1)[1]
        assert "<script src=" not in html


def test_card_counts_match_report(index: str) -> None:
    for card in _cards(index):
        report = (GALLERY / _report_link(card)).read_text(encoding="utf-8")
        summary = re.search(r'<p class="summary">(.*?)</p>', report, re.S).group(1)
        for label in ("BLOCKING", "CHECK", "OK", "NOT CHECKED"):
            shown = re.search(rf">{label} (\d+)</span>", card).group(1)
            counted = re.search(rf"(?:^|· ){label} (\d+)", summary).group(1)
            assert shown == counted, (label, card[:80])


def test_check_refs_report_lists_references_and_queries(index: str) -> None:
    cards = [c for c in _cards(index) if "--check-refs</span>" in c]
    assert len(cards) == 1
    report = (GALLERY / _report_link(cards[0])).read_text(encoding="utf-8")
    assert 'class="refs"' in report
    assert "Sent to external services" in report
