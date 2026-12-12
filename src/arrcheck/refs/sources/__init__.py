"""Bibliographic sources queried during reference verification."""

from __future__ import annotations

from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.sources.arxiv import ArxivSource
from arrcheck.refs.sources.base import Source
from arrcheck.refs.sources.crossref import CrossrefSource
from arrcheck.refs.sources.dblp import DblpSource
from arrcheck.refs.sources.semantic_scholar import SemanticScholarSource


def default_sources(cache: ResponseCache | None = None) -> list[Source]:
    """Sources in query order: Semantic Scholar, DBLP, Crossref, arXiv."""
    return [
        SemanticScholarSource(cache=cache),
        DblpSource(cache=cache),
        CrossrefSource(cache=cache),
        ArxivSource(cache=cache),
    ]
