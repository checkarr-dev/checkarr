"""Opt-in smoke tests against the real scholarly APIs (``pytest -m live``)."""

from __future__ import annotations

import pytest

from arrcheck.refs.cache import ResponseCache
from arrcheck.refs.model import CitedRef, RefStatus
from arrcheck.refs.normalize import title_tokens
from arrcheck.refs.sources import default_sources
from arrcheck.refs.sources.base import Source, SourceError
from arrcheck.refs.verify import verify_references

pytestmark = pytest.mark.live

_SOURCE_NAMES = [s.name for s in default_sources(None)]
# Differs from the known-paper title so its title phase cannot pre-fill the cache.
_PER_SOURCE_TITLE = (
    "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
)


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> list[Source]:
    """One set of sources for the module, so each source's throttle spans all tests."""
    return default_sources(ResponseCache(tmp_path_factory.mktemp("refs")))


def test_live_known_paper_matches(sources: list[Source]) -> None:
    ref = CitedRef(
        key="vaswani2017attention",
        origin="bib",
        title="Attention is All you Need",
        authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit"],
        authors_truncated=True,
        year=2017,
        venue="Advances in Neural Information Processing Systems",
        arxiv_id="1706.03762",
    )
    result = verify_references([ref], sources).results[0]
    assert result.status in {RefStatus.MATCH, RefStatus.PARTIAL_MINOR}, (
        f"status {result.status}; source errors: {result.source_errors}; "
        f"diffs: {[d.model_dump() for d in result.diffs]}; note: {result.note!r}"
    )


def test_live_fabricated_not_found(sources: list[Source]) -> None:
    ref = CitedRef(
        key="llama2031quantum",
        origin="bib",
        title="Quantum Llamas Recite Sanskrit Poetry Backwards",
        authors=["Zebulon Quixotic"],
        year=2031,
    )
    result = verify_references([ref], sources).results[0]
    detail = (
        f"status {result.status}; source errors: {result.source_errors}; "
        f"versions: {[v.model_dump() for v in result.versions]}"
    )
    assert result.status in {RefStatus.NOT_FOUND, RefStatus.UNVERIFIABLE}, detail
    if result.status is RefStatus.UNVERIFIABLE:
        assert result.source_errors, detail


@pytest.mark.parametrize("name", _SOURCE_NAMES)
def test_live_each_source_answers(sources: list[Source], name: str) -> None:
    source = next(s for s in sources if s.name == name)
    try:
        records = source.by_title(_PER_SOURCE_TITLE)
    except SourceError as exc:
        pytest.fail(f"source {name} failed ({exc.kind}): {exc}")
    wanted = title_tokens(_PER_SOURCE_TITLE)
    assert any(title_tokens(r.title) == wanted for r in records), (
        f"source {name} returned no record titled {_PER_SOURCE_TITLE!r}: "
        f"{[r.title for r in records]}"
    )
