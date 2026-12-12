"""Synthetic PDFs shared by the runner, renderer and CLI tests."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

BODY = "We study a small problem and report what we found about it."


def build_pdf(path: Path, headings: dict[int, str], num_pages: int) -> Path:
    doc = pymupdf.open()
    for number in range(1, num_pages + 1):
        page = doc.new_page(width=612, height=792)
        y = 100.0
        if number in headings:
            page.insert_text((72, y), headings[number], fontname="hebo", fontsize=13)
            y += 30
        for _ in range(12):
            page.insert_text((72, y), BODY, fontname="helv", fontsize=10)
            y += 16
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def long_pdf(tmp_path: Path) -> Path:
    """10 pages, Limitations on page 10: over the 8-page long limit."""
    headings = {1: "1 Introduction", 4: "2 Method", 10: "Limitations", 11: "References"}
    return build_pdf(tmp_path / "long.pdf", {k: v for k, v in headings.items() if k <= 10}, 10)


@pytest.fixture
def clean_pdf(tmp_path: Path) -> Path:
    headings = {1: "1 Introduction", 3: "2 Method", 5: "Limitations", 6: "References"}
    return build_pdf(tmp_path / "clean.pdf", headings, 6)


@pytest.fixture
def refs_pdf(tmp_path: Path) -> Path:
    """A clean 2-page paper whose References section cites the Attention paper."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "1 Introduction", fontname="hebo", fontsize=13)
    page.insert_text((72, 130), BODY, fontname="helv", fontsize=10)
    page.insert_text((72, 160), "Limitations", fontname="hebo", fontsize=13)
    page.insert_text((72, 190), BODY, fontname="helv", fontsize=10)
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "References", fontname="hebo", fontsize=13)
    page.insert_text(
        (72, 130),
        "Ashish Vaswani and Noam Shazeer. 2017. Attention is all you need.",
        fontname="helv",
        fontsize=10,
    )
    page.insert_text((82, 144), "In Proceedings of NeurIPS.", fontname="helv", fontsize=10)
    path = tmp_path / "refs.pdf"
    doc.save(path)
    doc.close()
    return path
