from __future__ import annotations

from pathlib import Path

import pytest

from arrcheck.precheck import run
from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.report import Severity
from arrcheck.precheck.run import CHECKS, run_precheck
from arrcheck.refs.sources.base import SourceError
from tests.refs.fakes import FakeSource, fake_sources


def _find(report, check_id):
    return [f for f in report.findings if f.check_id == check_id]


def test_run_precheck_synthetic(long_pdf: Path) -> None:
    report = run_precheck(long_pdf)
    page_limit = _find(report, "structure.page_limit")
    assert page_limit and page_limit[0].severity is Severity.BLOCKING
    assert run.exit_code(report) == 2
    assert report.mode == "author" and report.length == "long"
    assert report.network_calls == 0 and report.tool_version == "0.2.0"
    ids = {f.check_id for f in report.findings if f.severity is Severity.NOT_CHECKED}
    assert {"not_checked.fonts", "not_checked.citations", "not_checked.suggestion_depth"} <= ids


def test_clean_pdf_has_no_blocking(clean_pdf: Path) -> None:
    assert run.exit_code(run_precheck(clean_pdf)) == 0


def test_page_limit_defaults_and_override(clean_pdf: Path) -> None:
    assert "limit is 8" in _find(run_precheck(clean_pdf), "structure.page_limit")[0].detail
    short = run_precheck(clean_pdf, length="short")
    assert "limit is 4" in _find(short, "structure.page_limit")[0].detail
    assert short.length == "short"
    over = run_precheck(clean_pdf, length="short", page_limit=3)
    assert _find(over, "structure.page_limit")[0].severity is Severity.BLOCKING


def test_every_check_returns_findings(long_pdf: Path) -> None:
    from arrcheck.pdf_parser import parse_manuscript
    from arrcheck.precheck.form import load_form
    from arrcheck.precheck.pdf_facts import read_pdf_facts

    inp = CheckInput(
        ms=parse_manuscript(long_pdf, long_pdf.stem),
        facts=read_pdf_facts(long_pdf),
        declarations=None,
        form=load_form("arr-2026"),
        page_limit=8,
        authors=[],
    )
    assert len(CHECKS) == 11
    for check in CHECKS:
        assert len(check(inp)) >= 1, check.__name__


def test_check_exception_becomes_not_checked(
    long_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(inp: CheckInput):
        raise RuntimeError("kaboom detail")

    monkeypatch.setattr(run, "CHECKS", [boom, *CHECKS[1:]])
    report = run_precheck(long_pdf)
    hit = [f for f in report.findings if "kaboom detail" in f.detail]
    assert hit and hit[0].severity is Severity.NOT_CHECKED
    assert hit[0].check_id == "error.boom"


def test_checklist_is_loaded(long_pdf: Path, tmp_path: Path) -> None:
    bad = tmp_path / "answers.txt"
    bad.write_text("x")
    with pytest.raises(ValueError):
        run_precheck(long_pdf, checklist=bad)


BIB = """@inproceedings{vaswani2017,
  title = {Attention Is All You Need},
  author = {Vaswani, Ashish and Shazeer, Noam},
  year = {2017},
  booktitle = {NeurIPS},
}
"""


def _bib(tmp_path: Path) -> Path:
    path = tmp_path / "refs.bib"
    path.write_text(BIB, encoding="utf-8")
    return path


def test_default_run_makes_no_network_calls(
    clean_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("default_sources called")

    monkeypatch.setattr(run, "default_sources", forbidden)
    report = run_precheck(clean_pdf)
    assert report.network_calls == 0
    assert report.references is None and report.sent is None
    assert len(_find(report, "not_checked.citations")) == 1


def test_check_refs_with_fake_sources(refs_pdf: Path, tmp_path: Path) -> None:
    fakes = fake_sources()
    logged: list[str] = []
    report = run_precheck(
        refs_pdf, check_refs=True, bib=_bib(tmp_path), sources=fakes, progress=logged.append
    )
    assert report.references is not None and report.sent is not None
    assert [r.ref.key for r in report.references] == ["vaswani2017"]
    assert report.references[0].status.value == "MATCH"
    assert report.references[0].ref.location is not None
    assert report.network_calls == sum(f.requests for f in fakes) > 0
    assert logged
    assert not _find(report, "not_checked.citations")


def test_no_reference_list_bib_not_looked_up(long_pdf: Path, tmp_path: Path) -> None:
    # long_pdf has no References section: no bib entry can be confirmed as cited.
    fakes = fake_sources()
    report = run_precheck(long_pdf, check_refs=True, bib=_bib(tmp_path), sources=fakes)
    assert report.references == []
    assert report.network_calls == 0 == sum(f.requests for f in fakes)
    (finding,) = _find(report, "refs.unverifiable")
    assert "The 1 .bib entries were not looked up" in finding.detail


def test_lookup_crash_keeps_report(
    refs_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(refs: object, sources: list[FakeSource], **kwargs: object) -> None:
        sources[0].by_title("Attention Is All You Need")
        raise RuntimeError("boom")

    monkeypatch.setattr(run, "verify_references", crash)
    report = run_precheck(
        refs_pdf, check_refs=True, bib=_bib(tmp_path), sources=fake_sources()
    )
    (finding,) = _find(report, "error.references")
    assert finding.severity is Severity.NOT_CHECKED
    assert finding.detail == "The reference lookup could not run: RuntimeError: boom"
    # The title left the machine before the crash: the report must say so.
    assert report.references == []
    assert report.sent is not None
    assert [q.query for q in report.sent] == ["Attention Is All You Need"]
    assert report.network_calls == 1
    assert run.exit_code(report) == run.exit_code(run_precheck(refs_pdf))


def test_bib_without_check_refs_raises(clean_pdf: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--bib requires --check-refs"):
        run_precheck(clean_pdf, bib=_bib(tmp_path))


def test_all_sources_down_exit_code_unchanged(refs_pdf: Path, tmp_path: Path) -> None:
    baseline = run.exit_code(run_precheck(refs_pdf))
    report = run_precheck(
        refs_pdf,
        check_refs=True,
        bib=_bib(tmp_path),
        sources=fake_sources(error=SourceError("network", "down")),
    )
    assert report.references
    assert all(r.status.value == "UNVERIFIABLE" for r in report.references)
    assert not any(f.check_id == "refs.not_found" for f in report.findings)
    (unverifiable,) = _find(report, "refs.unverifiable")
    assert "vaswani2017: sources failed: " in unverifiable.detail
    assert "semantic_scholar (network: down)" in unverifiable.detail
    assert run.exit_code(report) == baseline


def test_bib_check_without_pdf_checks_every_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # An uncited entry is still looked up: there is no PDF to say what is cited.
    second = tmp_path / "more.bib"
    second.write_text("@misc{made2024, title = {A Title No Database Has}, author = {Nobody, Ned}, year = {2024}}\n"
                      "@misc{vaswani2017, title = {Shadowed Duplicate Key}}\n", encoding="utf-8")
    stub = tmp_path / "anthology.bib"
    stub.write_text("% comments only\n", encoding="utf-8")
    fakes = fake_sources()
    report = run.run_bib_check([_bib(tmp_path), stub, second], sources=fakes)
    assert report.references is not None
    assert {r.ref.key: r.status.value for r in report.references} == {
        "vaswani2017": "MATCH", "made2024": "NOT_FOUND"}
    assert report.length is None and report.paper == "refs.bib, anthology.bib, more.bib"
    (finding,) = _find(report, "refs.not_found")
    assert finding.locations == [] and "not located in the PDF" not in finding.detail
    assert report.network_calls == sum(f.requests for f in fakes) > 0


def test_bib_check_refuses_anthology_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "MAX_BIB_ENTRIES", 0)
    fakes = fake_sources()
    with pytest.raises(ValueError, match="full ACL Anthology export"):
        run.run_bib_check(_bib(tmp_path), sources=fakes)
    assert sum(f.requests for f in fakes) == 0


@pytest.mark.parametrize("target", ["pair_bib_with_pdf", "pdf_references"])
def test_reference_reading_crash_keeps_report(
    refs_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(run, target, crash)
    report = run_precheck(refs_pdf, check_refs=True, bib=_bib(tmp_path), sources=fake_sources())
    (finding,) = _find(report, "error.references")
    assert finding.severity is Severity.NOT_CHECKED
    assert finding.detail == "The reference lookup could not run: RuntimeError: boom"
    assert report.sent == [] and report.network_calls == 0
    assert run.exit_code(report) == run.exit_code(run_precheck(refs_pdf))


def test_bib_check_opens_the_links_of_web_entries(tmp_path: Path) -> None:
    from arrcheck.refs.links import LinkCheck
    from tests.refs.test_verify import FakeLinks

    real, fake = "https://github.com/QwenLM/Qwen3", "https://github.com/nobody/made-up-model"
    bib = tmp_path / "web.bib"
    bib.write_text(
        f"@misc{{qwen3, title = {{Qwen3 model weights}}, author = {{{{Qwen Team}}}}, url = {{{real}}}}}\n"
        f"@misc{{madeup, title = {{A model nobody released}}, author = {{Lee, Ann}}, url = {{{fake}}}}}\n",
        encoding="utf-8",
    )
    links = FakeLinks({real: LinkCheck("mentions_title", "it mentions the title"),
                       fake: LinkCheck("dead", "HTTP 404")})
    report = run.run_bib_check(bib, sources=fake_sources(), links=links)
    assert report.references is not None
    status = {r.ref.key: (r.status.value, r.link) for r in report.references}
    # The real page is a web page; a made-up entry does not escape through its link.
    assert status == {"qwen3": ("NOT_A_PAPER", "mentions_title"), "madeup": ("NOT_FOUND", "dead")}
    assert sorted(url for url, _ in links.calls) == sorted([real, fake])


def test_json_without_form_key_is_refused(clean_pdf: Path, tmp_path: Path) -> None:
    answers = tmp_path / "answers.json"
    answers.write_text('{"A1": {"answer": "yes", "section": "Section 7"}}')
    with pytest.raises(ValueError, match='"form": "arr-2026"'):
        run_precheck(clean_pdf, checklist=answers)


def test_json_form_key_selects_form(clean_pdf: Path, tmp_path: Path) -> None:
    answers = tmp_path / "answers.json"
    answers.write_text('{"form": "arr-2026", "A1": {"answer": "yes", "section": "Section 7"}}')
    run_precheck(clean_pdf, checklist=answers)
    answers.write_text('{"form": "arr-1999", "A1": {"answer": "yes", "section": "Section 7"}}')
    with pytest.raises(ValueError, match="arr-2026-10"):
        run_precheck(clean_pdf, checklist=answers)


def _web_ref_pdf(tmp_path: Path) -> Path:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "1 Introduction", fontname="hebo", fontsize=13)
    page.insert_text((72, 130), "We build on sparse experts (Smith, 2024).", fontname="helv", fontsize=10)
    page.insert_text((72, 160), "Limitations", fontname="hebo", fontsize=13)
    page.insert_text((72, 190), "This work has limits.", fontname="helv", fontsize=10)
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "References", fontname="hebo", fontsize=13)
    page.insert_text((72, 130), "J. Smith. 2024. Scaling laws for sparse experts.", fontname="helv", fontsize=10)
    page.insert_text((82, 144), "https://smith-lab.github.io/moe.", fontname="helv", fontsize=10)
    path = tmp_path / "web.pdf"
    doc.save(path)
    doc.close()
    return path


def test_reviewer_mode_opens_no_links(tmp_path: Path) -> None:
    from arrcheck.refs.links import LinkCheck
    from tests.refs.test_verify import FakeLinks

    pdf = _web_ref_pdf(tmp_path)
    url = "https://smith-lab.github.io/moe"
    # The same paper in author mode does open the link: the test can fail.
    author_links = FakeLinks({url: LinkCheck("mentions_title", "it mentions the title")})
    author = run_precheck(pdf, check_refs=True, sources=fake_sources(), links=author_links)
    assert author_links.calls

    links = FakeLinks({url: LinkCheck("mentions_title", "it mentions the title")})
    report = run_precheck(pdf, mode="reviewer", check_refs=True, sources=fake_sources(), links=links)
    assert links.calls == []
    assert report.sent is not None
    assert not [q for q in report.sent if q.kind == "url"]
    assert not _find(report, "refs.link_unchecked")
    overall = {q.field: q for q in report.reviewer or []}["overall_level"]
    assert overall.status != "found"
    assert any("not verified (links are not opened in reviewer mode)" in t for t in overall.not_checked)
    assert not _find(author, "refs.link_not_opened")


def test_reviewer_mode_has_no_suggestions_and_exit_0(long_pdf: Path) -> None:
    report = run_precheck(long_pdf, mode="reviewer")
    assert report.mode == "reviewer"
    assert report.suggestions == []
    assert report.reviewer is not None
    assert {q.field: q.status for q in report.reviewer}["length"] == "found"
    assert not _find(report, "not_checked.suggestion_depth")
    assert run.exit_code(report) == 0


LLM_BASE = "http://localhost:11434/v1"


def llm_transport(posts: list[str], *, fail_every: int = 0, label: str = "likely_real"):
    """A local LLM server: no checklist answers, one opinion label for references.

    With ``fail_every`` N, every Nth chat call returns HTTP 500.
    """
    import json

    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "qwen3:8b"}]})
        posts.append(json.loads(request.content)["messages"][1]["content"])
        if fail_every and len(posts) % fail_every == 0:
            return httpx.Response(500)
        system = json.loads(request.content)["messages"][0]["content"]
        reply = {"label": label, "explanation": "Same work."} if "one reference" in system else {"answers": []}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    return httpx.MockTransport(handler)


def fake_llm(tmp_path: Path, posts: list[str], **kwargs):
    from arrcheck.local_llm import LocalLLM
    from arrcheck.refs.cache import ResponseCache

    llm = LocalLLM(LLM_BASE, "qwen3:8b", cache=ResponseCache(tmp_path / "llm"),
                   transport=llm_transport(posts, **kwargs))
    llm.preflight()
    return llm


def test_llm_suggestions_attached(clean_pdf: Path, tmp_path: Path) -> None:
    posts: list[str] = []
    plain = run_precheck(clean_pdf)
    report = run_precheck(clean_pdf, llm=fake_llm(tmp_path, posts))
    assert posts
    lookup = [s for s in report.suggestions if s.mode == "lookup"]
    assert lookup and all(s.llm is not None and s.llm.status == "nothing_found" for s in lookup)
    assert all(s.llm is None for s in report.suggestions if s.mode == "author")
    assert [s.model_copy(update={"llm": None}) for s in report.suggestions] == plain.suggestions
    assert report.llm is not None
    assert (report.llm.model, report.llm.base_url) == ("qwen3:8b", LLM_BASE)
    assert report.llm.calls == len(posts) and report.llm.failed == 0
    assert report.network_calls == plain.network_calls == 0
    assert plain.llm is None


def test_llm_partial_failure_counts(clean_pdf: Path, tmp_path: Path) -> None:
    from arrcheck.precheck.render import header_text

    posts: list[str] = []
    report = run_precheck(clean_pdf, llm=fake_llm(tmp_path, posts, fail_every=2), llm_context=2500)
    assert report.llm is not None and report.llm.calls == len(posts) >= 2
    assert report.llm.failed == len(posts) // 2 > 0
    assert any(s.llm is not None and s.llm.status == "no_answer" for s in report.suggestions)
    expected = f"LLM: qwen3:8b at {LLM_BASE}, {report.llm.calls} calls, {report.llm.failed} failed"
    assert expected in header_text(report).splitlines()


def test_llm_opinions_need_check_refs(refs_pdf: Path, tmp_path: Path) -> None:
    def nothing() -> list[FakeSource]:
        return [FakeSource(n) for n in ("semantic_scholar", "dblp", "crossref", "arxiv")]  # type: ignore[arg-type]

    posts: list[str] = []
    report = run_precheck(refs_pdf, llm=fake_llm(tmp_path / "a", posts))
    assert report.references is None
    assert not any("Citation as written" in p for p in posts)

    posts = []
    report = run_precheck(refs_pdf, check_refs=True, sources=nothing(), llm=fake_llm(tmp_path / "b", posts))
    assert report.references is not None
    warnings = [r for r in report.references if r.status.value == "NOT_FOUND"]
    assert warnings and all(r.llm_opinion is not None for r in warnings)
    assert warnings[0].llm_opinion.label == "likely_real"
    assert _find(report, "refs.not_found")  # the warning is still listed


def test_llm_opinions_in_bib_check(tmp_path: Path) -> None:
    bib = tmp_path / "made.bib"
    bib.write_text("@misc{made2024, title = {A Title No Database Has}, author = {Nobody, Ned}, year = {2024}}\n",
                   encoding="utf-8")
    posts: list[str] = []
    report = run.run_bib_check(bib, sources=fake_sources(), llm=fake_llm(tmp_path, posts, label="likely_harmless"))
    assert report.suggestions == []
    assert report.references is not None
    (made,) = report.references
    assert made.llm_opinion is not None and made.llm_opinion.label == "likely_harmless"
    assert report.llm is not None and report.llm.calls == len(posts) == 1


def test_llm_crash_keeps_report(clean_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("llm boom")

    monkeypatch.setattr(run, "llm_suggest", crash)
    plain = run_precheck(clean_pdf)
    report = run_precheck(clean_pdf, llm=fake_llm(tmp_path, []))
    (finding,) = _find(report, "error.llm")
    assert finding.severity is Severity.NOT_CHECKED
    assert "RuntimeError: llm boom" in finding.detail
    assert report.suggestions == plain.suggestions
    assert run.exit_code(report) == run.exit_code(plain)


def test_llm_progress_per_section(clean_pdf: Path, tmp_path: Path) -> None:
    posts: list[str] = []
    messages: list[str] = []
    run_precheck(clean_pdf, llm=fake_llm(tmp_path, posts), progress=messages.append)
    reading = [m for m in messages if m.startswith("LLM reading section ")]
    assert len(reading) == len(posts) > 0
    assert reading[-1].startswith(f"LLM reading section {len(posts)}/{len(posts)}: ")


def test_llm_context_too_small_is_an_error(clean_pdf: Path, tmp_path: Path) -> None:
    posts: list[str] = []
    with pytest.raises(ValueError, match="too small"):
        run_precheck(clean_pdf, llm=fake_llm(tmp_path, posts), llm_context=1500)
    assert posts == []


def test_reviewer_mode_refuses_llm(clean_pdf: Path, tmp_path: Path) -> None:
    posts: list[str] = []
    with pytest.raises(ValueError, match="reviewer mode"):
        run_precheck(clean_pdf, mode="reviewer", llm=fake_llm(tmp_path, posts))
    assert posts == []
