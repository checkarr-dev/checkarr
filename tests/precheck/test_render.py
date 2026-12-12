from __future__ import annotations

import re
from collections import Counter
from html import escape
from pathlib import Path

from arrcheck.precheck.render import crop_png, render_html, summary_text
from arrcheck.precheck.report import RULES, Location, Suggestion
from arrcheck.precheck.run import run_precheck


def test_render_self_contained(long_pdf: Path) -> None:
    report = run_precheck(long_pdf)
    html = render_html(report, long_pdf)
    assert '<h1><img src="data:image/png;base64,' in html
    assert '<link rel="icon" type="image/png" href="data:image/png;base64,' in html
    assert "data:image/png;base64," in html.split("</h1>", 1)[1]
    assert "<script src=" not in html
    allowed = set(RULES.values()) | {"https://github.com/acl-org/aclpubcheck"}
    for url in re.findall(r"https?://[^\s\"'<>)]+", html):
        assert url in allowed, url
    assert "<details " in html
    assert "BLOCKING 1" in html


def test_render_escapes_text(long_pdf: Path) -> None:
    report = run_precheck(long_pdf)
    report.findings[0].detail = "<script>alert(1)</script>"
    html = render_html(report, long_pdf)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def _with_suggestions(long_pdf: Path, suggestions: list[Suggestion]):
    report = run_precheck(long_pdf)
    report.suggestions = suggestions
    return report


def _lookup(item_id: str, status: str = "nothing_found", **kw) -> Suggestion:
    return Suggestion(
        item_id=item_id,
        question=f"Question {item_id}?",
        guidance=f"Guidance {item_id}.",
        mode="lookup",
        status=status,
        **kw,
    )


def test_checklist_section_rendered(long_pdf: Path) -> None:
    found = _lookup(
        "A1",
        "found",
        sections=["Section 4.1", "Appendix B"],
        locations=[Location(page=1, bbox=(72, 72, 300, 100), quote="limits here")],
    )
    html = render_html(_with_suggestions(long_pdf, [found]), long_pdf)
    section = html.split("CHECKLIST (suggestions; you answer on OpenReview)", 1)[1]
    assert "Yes · Section 4.1, Appendix B" in section
    assert "limits here" in section
    assert "<img" in section


def test_nothing_found_text(long_pdf: Path) -> None:
    html = render_html(_with_suggestions(long_pdf, [_lookup("B1")]), long_pdf)
    assert "Nothing found: add it, or answer No with a justification" in html
    assert "Guidance B1." in html


def test_author_item_text(long_pdf: Path) -> None:
    s = Suggestion(item_id="E1", question="Q?", guidance="G.", mode="author", status="author")
    html = render_html(_with_suggestions(long_pdf, [s]), long_pdf)
    assert "You answer this" in html


def test_summary_counts(long_pdf: Path) -> None:
    items = [_lookup("A1", "found", sections=["Section 1"])]
    items += [_lookup(f"X{i}") for i in range(11)]
    items.append(Suggestion(item_id="E1", question="Q", guidance="G", mode="author", status="author"))
    assert summary_text(_with_suggestions(long_pdf, items)).endswith(" · checklist 1/12 found")
    assert "checklist" not in summary_text(_with_suggestions(long_pdf, []))


def test_escapes_passage(long_pdf: Path) -> None:
    s = _lookup("A1", "found", locations=[Location(page=1, quote='a < b & "c"')])
    html = render_html(_with_suggestions(long_pdf, [s]), long_pdf)
    assert "a &lt; b &amp; &quot;c&quot;" in html
    assert 'a < b & "c"' not in html


def test_crop_png_bytes(long_pdf: Path) -> None:
    import pymupdf

    with pymupdf.open(long_pdf) as doc:
        png = crop_png(doc, Location(page=1, bbox=(72, 72, 300, 100)))
        assert png is not None and png.startswith(b"\x89PNG")
        assert crop_png(doc, Location(page=1)) is None


def _refs_report(long_pdf: Path):
    from arrcheck.refs.model import (
        CitedRef,
        DiffItem,
        DiffKind,
        DiffStatus,
        FieldDiff,
        ReferenceResult,
        RefStatus,
        SentQuery,
        SourceRecord,
    )

    report = run_precheck(long_pdf)
    rec = SourceRecord(
        source="dblp",
        identifier="x",
        title="Attention is all you need",
        authors=["John Smith", "Ann Lee"],
        year=2017,
        url="https://dblp.org/rec/x",
    )
    good = ReferenceResult(
        ref=CitedRef(
            key="smith2017",
            origin="bib",
            title="Attention <script>alert(1)</script>",
            authors=["John Smyth", "Ann Lee"],
            year=2017,
        ),
        status=RefStatus.PARTIAL_MINOR,
        diffs=[
            FieldDiff(
                field="authors",
                status=DiffStatus.minor,
                cited="John Smyth; Ann Lee",
                found="John Smith; Ann Lee",
                items=[
                    DiffItem(
                        kind=DiffKind.spelling, position=1, cited="John Smyth", found="John Smith"
                    )
                ],
            )
        ],
        versions=[rec],
    )
    missing = ReferenceResult(
        ref=CitedRef(key="pdf:3", origin="pdf", title="Ghost paper"),
        status=RefStatus.UNVERIFIABLE,
        source_errors={"crossref": "timeout"},
    )
    report.references = [good, missing]
    report.sent = [
        SentQuery(source="crossref", kind="title", query="Ghost paper"),
        SentQuery(source="semantic_scholar", kind="title", query="Attention"),
    ]
    return report


def test_refs_section_absent_without_check_refs(long_pdf: Path) -> None:
    html = render_html(run_precheck(long_pdf), long_pdf)
    assert 'class="refs"' not in html
    assert "Sent to external services" not in html


def test_refs_marks_differing_author(long_pdf: Path) -> None:
    html = render_html(_refs_report(long_pdf), long_pdf)
    assert '<section class="refs"><h2>References (2)</h2>' in html
    assert "<mark>John Smyth</mark>" in html
    assert "<mark>John Smith</mark>" in html
    assert "[3]" in html and "smith2017" in html
    assert "timeout" in html


def test_refs_escapes_titles(long_pdf: Path) -> None:
    html = render_html(_refs_report(long_pdf), long_pdf)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_sent_list_rendered(long_pdf: Path) -> None:
    html = render_html(_refs_report(long_pdf), long_pdf)
    assert "<summary>Sent to external services</summary>" in html
    block = html[html.index("Sent to external services") :]
    assert block.index("semantic_scholar") < block.index("crossref")
    assert "Ghost paper" in block


def test_still_self_contained(long_pdf: Path) -> None:
    html = render_html(_refs_report(long_pdf), long_pdf)
    assert "<script" not in html
    allowed = set(RULES.values()) | {
        "https://github.com/acl-org/aclpubcheck",
        "https://dblp.org/rec/x",
    }
    for url in re.findall(r"https?://[^\s\"'<>)]+", html):
        assert url in allowed, url
    assert 'href="https://dblp.org/rec/x"' in html


def _title_html(cited: str, record: str, items: list) -> tuple[str, str]:
    from arrcheck.precheck.render import _cells
    from arrcheck.refs.model import (
        CitedRef,
        DiffStatus,
        FieldDiff,
        ReferenceResult,
        RefStatus,
        SourceRecord,
    )

    diff = FieldDiff(field="title", status=DiffStatus.minor, items=items)
    result = ReferenceResult(
        ref=CitedRef(key="k", origin="bib", title=cited),
        status=RefStatus.PARTIAL_MINOR,
        diffs=[diff],
        versions=[SourceRecord(source="dblp", identifier="x", title=record)],
    )
    return _cells("title", result, diff)


def test_title_spelling_marked_on_both_sides() -> None:
    from arrcheck.refs.model import DiffItem, DiffKind

    cited, record = _title_html(
        "Transformers for Lenguage modelling",
        "Transformers for Language modelling",
        [DiffItem(kind=DiffKind.spelling, cited="lenguage", found="language")],
    )
    assert cited == "Transformers for <mark>Lenguage</mark> modelling"
    assert record == "Transformers for <mark>Language</mark> modelling"


def test_title_marks_accented_words_without_strays() -> None:
    from arrcheck.refs.model import DiffItem, DiffKind

    cited, record = _title_html(
        'Learning with M{\\"u}ller graphs',
        "Learning with Müller graphs",
        [DiffItem(kind=DiffKind.word_removed, cited="muller")],
    )
    assert cited == "Learning with <mark>Müller</mark> graphs"
    assert "<mark>M</mark>" not in cited
    _, record = _title_html(
        "Learning with graphs",
        "Learning with Müller graphs",
        [DiffItem(kind=DiffKind.word_added, found="muller")],
    )
    assert record == "Learning with <mark>Müller</mark> graphs"


def test_not_found_shows_failed_optional_source(long_pdf: Path) -> None:
    from arrcheck.refs.model import CitedRef, ReferenceResult, RefStatus

    report = run_precheck(long_pdf)
    report.references = [
        ReferenceResult(
            ref=CitedRef(key="ghost2020", origin="bib", title="Ghost paper"),
            status=RefStatus.NOT_FOUND,
            source_errors={"dblp": "blocked: dblp.org: HTTP 202 bot-check page"},
        )
    ]
    html = render_html(report, long_pdf)
    assert "<li>dblp: blocked: dblp.org: HTTP 202 bot-check page</li>" in html


def test_reviewer_html_has_questions_not_severities(long_pdf: Path) -> None:
    from arrcheck.precheck.form import load_reviewer_form

    report = run_precheck(long_pdf, mode="reviewer")
    html = render_html(report, long_pdf)
    assert report.reviewer
    for q in report.reviewer:
        assert escape(q.question) in html
    labels = {"found": "Problem found", "nothing_found": "No problem found",
              "not_checked": "Not checked", "your_judgment": "Your judgment"}
    for status in {q.status for q in report.reviewer}:
        assert f'<span class="status">{labels[status]}</span>' in html
    assert "BLOCKING" not in html.split("</style>", 1)[1]
    for item in load_reviewer_form().items:
        if item.default:
            assert escape(item.default) not in html
    assert "you answer each question on OpenReview" in html


def test_reviewer_summary_text(long_pdf: Path) -> None:
    report = run_precheck(long_pdf, mode="reviewer")
    n = Counter(q.status for q in report.reviewer)
    assert summary_text(report) == (
        f"Reviewer checklist: problem found {n['found']} · no problem found {n['nothing_found']} · "
        f"not checked {n['not_checked']} · your judgment {n['your_judgment']}"
    )


def test_reviewer_question_groups_findings_by_severity() -> None:
    from arrcheck.precheck.render import _question_html
    from arrcheck.precheck.report import Finding, ReviewerQuestion, Severity

    def finding(title: str, severity: Severity) -> Finding:
        return Finding(check_id=f"x.{title}", severity=severity, title=title, detail="d")

    q = ReviewerQuestion(
        field="f", question="Q?", status="found", checked="c",
        not_checked=["Unchecked title"],
        findings=[finding("Check title", Severity.CHECK), finding("Ok title", Severity.OK),
                  finding("Unchecked title", Severity.NOT_CHECKED)],
    )  # fmt: skip
    html = _question_html(q, None)
    outside, details = html.split("<details>", 1)
    assert outside.count("Check title") == 1 and "Check title" not in details
    assert "<summary>Checked and passed (1)</summary>" in details
    assert "Ok title" in details and "Ok title" not in outside
    assert html.count("Unchecked title") == 1
    assert "Not checked: Unchecked title" in html
    assert "CHECK<" not in html and "BLOCKING" not in html


def test_reviewer_citations_text_opens_no_links(long_pdf: Path) -> None:
    report = run_precheck(long_pdf, mode="reviewer")
    (citations,) = [f for f in report.findings if f.check_id == "not_checked.citations"]
    assert "opens the links" not in citations.detail
    assert "never opened" in citations.detail
    author = run_precheck(long_pdf)
    (citations,) = [f for f in author.findings if f.check_id == "not_checked.citations"]
    assert "opens the links" in citations.detail


def _llm_report(long_pdf: Path, suggestions: list[Suggestion]):
    from arrcheck.local_llm import LLMRun

    report = _with_suggestions(long_pdf, suggestions)
    report.llm = LLMRun(model="qwen3:8b", base_url="http://localhost:11434/v1", calls=7, failed=2)
    return report


def _articles(html: str) -> list[str]:
    section = html.split("CHECKLIST (suggestions; you answer on OpenReview)", 1)[1]
    return re.findall(r"<article>.*?</article>", section.split("</section>", 1)[0])


def test_llm_suggestion_html(long_pdf: Path) -> None:
    from arrcheck.precheck.report import LLMSuggestion

    llm_loc = Location(page=1, bbox=(72, 72, 300, 100), quote="the llm passage")
    rule_loc = Location(page=1, bbox=(72, 200, 300, 230), quote="the rule passage")
    llm_found = LLMSuggestion(status="found", reason="States the limits.", sections=["Section 4"],
                              locations=[llm_loc])
    differ = _lookup("A1", "found", sections=["Section 2"], locations=[rule_loc], llm=llm_found)
    same = _lookup("A2", "found", sections=["Section 4"],
                   locations=[llm_loc.model_copy(update={"quote": "rule text"})], llm=llm_found)
    ungrounded = _lookup("B1", llm=LLMSuggestion(status="not_grounded"))
    silent = _lookup("C1", llm=LLMSuggestion(status="no_answer"))
    html = render_html(_llm_report(long_pdf, [differ, same, ungrounded, silent]), long_pdf)
    a1, a2, b1, c1 = _articles(html)

    assert "LLM: qwen3:8b at http://localhost:11434/v1, 7 calls, 2 failed" in html
    assert ">LLM<" in a1 and "States the limits." in a1
    assert a1.index("the llm passage") < a1.index("the rule passage")
    assert "Section 2" in a1
    assert "rule text" not in a2 and a2.count("<img") == 1
    assert "the LLM&#x27;s quote was not found in the paper" in b1
    assert "Nothing found: add it, or answer No with a justification" in b1
    assert "LLM did not answer" in c1


def test_llm_opinion_html(long_pdf: Path) -> None:
    from arrcheck.refs.model import CitedRef, LLMOpinion, ReferenceResult, RefStatus

    def warning(key: str, opinion: LLMOpinion) -> ReferenceResult:
        return ReferenceResult(ref=CitedRef(key=key, origin="bib", title=f"Title {key}"),
                               status=RefStatus.NOT_FOUND, llm_opinion=opinion)

    report = _llm_report(long_pdf, [])
    report.references = [
        warning("real1", LLMOpinion(label="likely_real", explanation="No such paper exists.")),
        warning("harm1", LLMOpinion(label="likely_harmless", explanation="A workshop version.")),
        warning("none1", LLMOpinion(label=None)),
    ]
    html = render_html(report, long_pdf)
    real, harm, none = re.findall(r'<details><summary><span class="badge.*?</details>', html)
    assert "NOT_FOUND" in real and "Title real1" in real
    assert "likely real" in real and "No such paper exists." in real
    assert "likely harmless" in harm and "A workshop version." in harm
    assert "LLM did not answer" in none


def test_llm_found_keywords_nothing(long_pdf: Path) -> None:
    from arrcheck.precheck.report import LLMSuggestion

    llm_loc = Location(page=1, bbox=(72, 72, 300, 100), quote="the llm passage")
    llm_found = LLMSuggestion(status="found", sections=["Section 4"], locations=[llm_loc])
    s = _lookup("B1", llm=llm_found)
    (b1,) = _articles(render_html(_llm_report(long_pdf, [s]), long_pdf))
    assert "the llm passage" in b1
    assert "Keyword search found nothing." in b1
    assert "Nothing found" not in b1 and "answer No" not in b1
    assert "Guidance B1." not in b1
