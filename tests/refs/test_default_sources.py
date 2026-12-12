"""Tests for the default source list."""

from __future__ import annotations

from arrcheck.refs.sources import default_sources
from arrcheck.refs.sources.arxiv import ArxivSource
from arrcheck.refs.sources.crossref import CrossrefSource
from arrcheck.refs.sources.dblp import DblpSource
from arrcheck.refs.sources.semantic_scholar import SemanticScholarSource


def test_default_sources_order() -> None:
    srcs = default_sources()
    assert [type(s) for s in srcs] == [
        SemanticScholarSource,
        DblpSource,
        CrossrefSource,
        ArxivSource,
    ]
    assert [s.name for s in srcs] == ["semantic_scholar", "dblp", "crossref", "arxiv"]
