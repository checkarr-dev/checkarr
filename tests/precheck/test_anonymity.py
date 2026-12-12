"""Unit tests for anonymity pre-checks."""

from __future__ import annotations

import pytest

from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.checks.anonymity import (
    check_acknowledgements,
    check_author_names,
    check_links,
    check_metadata,
)
from arrcheck.precheck.form import load_form
from arrcheck.precheck.pdf_facts import LinkFact, PdfFacts, TextRun
from arrcheck.precheck.report import RULES, Finding, Severity
from arrcheck.schemas import ParsedManuscript
from tests.precheck.builders import make_facts, make_ms

_FORM = load_form("arr-2026")


def _inp(
    ms: ParsedManuscript,
    *,
    facts: PdfFacts | None = None,
    authors: list[str] | None = None,
) -> CheckInput:
    return CheckInput(
        ms=ms,
        facts=facts if facts is not None else make_facts(ms.num_pages),
        declarations=None,
        form=_FORM,
        page_limit=8,
        authors=list(authors) if authors is not None else [],
    )


def _run(page: int, text: str, y0: float = 100.0) -> TextRun:
    return TextRun(
        page=page,
        bbox=(72.0, y0, 290.0, y0 + 14.0),
        text=text,
        size=10.0,
        render_mode=0,
        color=(0.0, 0.0, 0.0),
        opacity=1.0,
    )


def _assert_locations_or_reason(findings: list[Finding]) -> None:
    assert findings, "every check must return at least one finding"
    for f in findings:
        if f.severity is not Severity.OK:
            assert f.locations or f.detail.strip(), (
                f"non-OK finding {f.check_id} missing locations and detail"
            )


# ---------------------------------------------------------------------------
# Required cases
# ---------------------------------------------------------------------------


def test_name_on_front_page_blocking() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Great Paper Title", "Jane Doe, University of Example"]),
            ("abstract", "Abstract", 1, ["We propose a new method."]),
            ("1", "Introduction", 1, ["This paper studies NLP."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    _assert_locations_or_reason(findings)
    blocking = [f for f in findings if f.severity is Severity.BLOCKING]
    assert blocking
    assert all(f.check_id == "anon.author_name" for f in blocking)
    assert all(f.rule_url == RULES["anonymity"] for f in blocking)
    assert any(loc.page == 1 for f in blocking for loc in f.locations)


def test_initial_form_matches() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Paper Title", "J. Doe"]),
            ("abstract", "Abstract", 1, ["Abstract text."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    _assert_locations_or_reason(findings)
    assert any(
        f.check_id == "anon.author_name" and f.severity is Severity.BLOCKING
        for f in findings
    )


def test_self_citation_not_flagged() -> None:
    """Third-person self-citation in the body and its entry in References are allowed."""
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous ACL Submission"]),
            ("abstract", "Abstract", 1, ["We build on prior work."]),
            (
                "1",
                "Introduction",
                1,
                [
                    "As shown by Doe et al. (2024), pretraining improves accuracy.",
                    "Following Jane Doe et al. (2024) and J. Doe (2023), we evaluate on benchmarks.",
                    "Earlier studies (Jane Doe and Bob Smith, 2024) reported similar gains.",
                ],
            ),
            (
                "references",
                "References",
                9,
                [
                    "Jane Doe. 2024. Pretraining at Scale. In Proceedings of ACL.",
                    "Doe, Jane and Bob Smith. 2023. Benchmark Analysis.",
                ],
            ),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    assert len(findings) == 1
    assert findings[0].check_id == "anon.author_name"
    assert findings[0].severity is Severity.OK
    assert not any(
        f.severity in (Severity.BLOCKING, Severity.CHECK) for f in findings
    )


def test_name_in_body_check() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous ACL Submission"]),
            ("abstract", "Abstract", 1, ["Abstract text."]),
            ("2", "Method", 3, ["The annotations were verified by Jane Doe internally."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    _assert_locations_or_reason(findings)
    checks = [f for f in findings if f.severity is Severity.CHECK]
    assert checks
    assert all(f.check_id == "anon.author_name" for f in checks)
    assert not any(f.severity is Severity.BLOCKING for f in findings)
    assert any(loc.page == 3 for f in checks for loc in f.locations)


def test_name_in_link_uri_above_abstract_blocking() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous ACL Submission", "Project page"]),
            ("abstract", "Abstract", 1, ["We study things."]),
        ]
    )
    facts = make_facts(
        1,
        links=[
            LinkFact(
                page=1,
                bbox=(72.0, 92.0, 220.0, 106.0),
                uri="https://github.com/janedoe/awesome-nlp",
            )
        ],
    )
    findings = check_author_names(_inp(ms, facts=facts, authors=["Jane Doe"]))
    _assert_locations_or_reason(findings)
    blocking = [f for f in findings if f.severity is Severity.BLOCKING]
    assert blocking
    assert all(f.check_id == "anon.author_name" for f in blocking)
    assert any(loc.page == 1 for f in blocking for loc in f.locations)


def test_name_in_own_url_is_check_not_blocking() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous ACL Submission"]),
            ("abstract", "Abstract", 1, ["We study things."]),
            ("1", "Introduction", 1, ["1Code available at https://github.com/janedoe/gta."]),
        ]
    )
    facts = make_facts(
        1,
        links=[
            LinkFact(
                page=1,
                bbox=(72.0, 112.0, 220.0, 126.0),
                uri="https://github.com/janedoe/gta",
            )
        ],
        runs=[_run(1, "1Code available at https://github.com/janedoe/gta.", y0=112.0)],
    )
    findings = check_author_names(_inp(ms, facts=facts, authors=["Jane Doe"]))
    assert not any(f.severity is Severity.BLOCKING for f in findings)
    checks = [f for f in findings if f.severity is Severity.CHECK]
    assert checks
    assert all("janedoe" in f.detail for f in checks)


def test_third_party_github_link_not_flagged() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["We study tagging."]),
            (
                "2",
                "Related Work",
                3,
                [
                    "Smith et al. (2023) train a tagger; their model is available at "
                    "https://github.com/smith/tagger."
                ],
            ),
            ("4", "Experiments", 5, ["We align with WhisperX.", "7https://github.com/m-bain/whisperX"]),
        ]
    )
    facts = make_facts(
        5,
        links=[
            LinkFact(page=3, bbox=(72.0, 72.0, 240.0, 86.0), uri="https://github.com/smith/tagger"),
            LinkFact(page=5, bbox=(72.0, 92.0, 240.0, 106.0), uri="https://github.com/m-bain/whisperX"),
        ],
        runs=[_run(5, "7https://github.com/m-bain/whisperX", y0=92.0)],
    )
    findings = check_links(_inp(ms, facts=facts))
    assert [f.severity for f in findings] == [Severity.OK]


def test_own_code_link_flagged() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["We study tagging."]),
            ("4", "Experiments", 5, ["Our code is available at https://github.com/jdoe/proj."]),
        ]
    )
    facts = make_facts(
        5,
        links=[LinkFact(page=5, bbox=(72.0, 72.0, 240.0, 86.0), uri="https://github.com/jdoe/proj")],
    )
    findings = check_links(_inp(ms, facts=facts))
    checks = [f for f in findings if f.severity is Severity.CHECK]
    assert checks
    assert all("jdoe/proj" in f.detail for f in checks)


def test_github_io_user_page_flagged() -> None:
    url = "https://jdoe.github.io/textbench/"
    ms = make_ms(
        [
            ("1", "Introduction", 2, [f"Our demo, annotated data, model, and code will be released at {url}."]),
        ]
    )
    facts = make_facts(2, links=[LinkFact(page=2, bbox=(72.0, 72.0, 240.0, 86.0), uri=url)])
    findings = check_links(_inp(ms, facts=facts))
    assert [f.severity for f in findings] == [Severity.CHECK]
    assert "jdoe.github.io" in findings[0].title


@pytest.mark.parametrize(
    "url", ["https://anonymousdemo.github.io/SoundBench/", "https://github.com/anonymous-acl26/proj"]
)
def test_anonymous_account_link_not_flagged(url: str) -> None:
    ms = make_ms([("1", "Introduction", 1, [f"Our code is available at {url}."])])
    facts = make_facts(1, links=[LinkFact(page=1, bbox=(72.0, 72.0, 240.0, 86.0), uri=url)])
    assert [f.severity for f in check_links(_inp(ms, facts=facts))] == [Severity.OK]


@pytest.mark.parametrize(
    ("email", "author"),
    [
        ("chenmei@cs.example.edu", "Mei Chen"),
        ("park_jisoo@cs.example.edu", "Jisoo Park"),
        ("alex.morgan@example.edu", "Alex Morgan"),
    ],
)
def test_author_email_on_first_page_blocking(email: str, author: str) -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous ACL Submission"]),
            ("abstract", "Abstract", 1, ["We study things."]),
            ("1", "Introduction", 1, ["This paper studies NLP.", f"*Corresponding author Emails: {email}"]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=[author, "Jane Doe"]))
    assert [(f.severity, f.title) for f in findings] == [(Severity.BLOCKING, "Author email address")]
    assert findings[0].locations[0].quote == email


def test_other_email_addresses_not_flagged() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous ACL Submission"]),
            ("abstract", "Abstract", 1, ["We study things."]),
            ("3", "Data", 4, ["Annotators could write to alexbrown000@example.com or jd3242@example.edu."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Mei Chen", "Jisoo Park"]))
    assert [f.severity for f in findings] == [Severity.OK]


@pytest.mark.parametrize(
    "sentence",
    [
        "The code is released at {url}.",
        "We also release the data at {url}.",
        "We are releasing the checkpoints at {url}.",
        "We provide the implementation at {url}.",
        "The code is hosted at {url}.",
        "The code can be accessed at {url}.",
        "All code and data are released at {url}.",
        "Repository: {url}",
        "GitHub: {url}",
        "See {url} for code.",
        "We provide a reference implementation at {url}.",
        "We provide a PyTorch implementation ({url}).",
        "We provide an anonymized repository at {url}.",
        "We provide a demo at {url}.",
        "We host a demo at {url}.",
        "We provide pretrained weights at {url}.",
    ],
)
def test_own_link_phrasings_flagged_past_page_two(sentence: str) -> None:
    url = "https://github.com/jdoe/proj"
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["We study tagging."]),
            ("4", "Experiments", 5, [sentence.format(url=url)]),
        ]
    )
    facts = make_facts(5, links=[LinkFact(page=5, bbox=(72.0, 72.0, 240.0, 86.0), uri=url)])
    findings = check_links(_inp(ms, facts=facts))
    assert any(f.severity is Severity.CHECK and "jdoe/proj" in f.detail for f in findings)


@pytest.mark.parametrize(
    "sentence",
    [
        "We use CodeLlama ({url}) for code generation.",
        "We use spaCy ({url}) for data preprocessing.",
        "We use the tool of Kim et al. ({url}) for data cleaning.",
        "Following Lee et al. ({url}), we share parameters across layers.",
        "Following Lee et al. ({url}), we share weights across layers.",
        "Following Kim et al. ({url}), we share the embedding weights between encoder and decoder.",
        "As in Kim et al. ({url}), we provide a comparison of model sizes.",
        "As in Kim et al. ({url}), we share the same data splits across runs.",
        "Unlike Lee et al. ({url}), we provide a model that is robust.",
    ],
)
def test_third_party_tool_sentences_not_flagged_past_page_two(sentence: str) -> None:
    url = "https://github.com/x/y"
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["We study tagging."]),
            ("4", "Experiments", 5, [sentence.format(url=url)]),
        ]
    )
    facts = make_facts(5, links=[LinkFact(page=5, bbox=(72.0, 72.0, 240.0, 86.0), uri=url)])
    findings = check_links(_inp(ms, facts=facts))
    assert [f.severity for f in findings] == [Severity.OK]


def test_margin_code_link_flagged_on_any_body_page() -> None:
    # A personal code link: "Code: <url>" in the top margin of a body page.
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["We study tagging."]),
            ("2", "Related Work", 4, ["Smith et al. (2023) train a tagger."]),
        ]
    )
    url = "https://github.com/doe-lab/our-code"
    facts = make_facts(
        4,
        links=[LinkFact(page=4, bbox=(72.0, 20.0, 260.0, 33.0), uri=url)],
        runs=[_run(4, f"Code: {url}", y0=20.0)],
    )
    findings = check_links(_inp(ms, facts=facts))
    assert any(f.severity is Severity.CHECK and "doe-lab" in f.detail for f in findings)


def test_no_authors_not_checked() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Some text."])])
    findings = check_author_names(_inp(ms, authors=[]))
    assert len(findings) == 1
    f = findings[0]
    assert f.check_id == "anon.author_name"
    assert f.severity is Severity.NOT_CHECKED
    assert "pass --authors to search for your names; they never leave your machine" in f.detail


def test_metadata_author_blocking() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Some text."])])
    facts = make_facts(1, metadata={"author": "Jane Doe"})
    findings = check_metadata(_inp(ms, facts=facts))
    _assert_locations_or_reason(findings)
    assert len(findings) == 1
    f = findings[0]
    assert f.check_id == "anon.metadata_author"
    assert f.severity is Severity.BLOCKING
    assert f.rule_url == RULES["anonymity"]
    assert "Jane Doe" in f.detail


def test_metadata_anonymous_ok() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Some text."])])
    for meta in [{}, {"author": ""}, {"author": "Anonymous"}, {"author": "ANONYMOUS"}]:
        facts = make_facts(1, metadata=meta)
        findings = check_metadata(_inp(ms, facts=facts))
        assert len(findings) == 1
        assert findings[0].check_id == "anon.metadata_author"
        assert findings[0].severity is Severity.OK


def test_github_link_check() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["Code is released online."]),
        ]
    )
    facts = make_facts(
        1,
        links=[
            LinkFact(
                page=1,
                bbox=(72.0, 92.0, 240.0, 106.0),
                uri="https://github.com/some-lab/cool-project",
            )
        ],
    )
    findings = check_links(_inp(ms, facts=facts))
    _assert_locations_or_reason(findings)
    checks = [f for f in findings if f.severity is Severity.CHECK]
    assert checks
    assert all(f.check_id == "anon.personal_link" for f in checks)
    assert all(f.rule_url == RULES["anonymity"] for f in checks)
    assert not any(f.severity is Severity.BLOCKING for f in findings)
    assert any(loc.page == 1 for f in checks for loc in f.locations)


def test_anonymous_4open_ok() -> None:
    ms = make_ms(
        [
            (
                "1",
                "Introduction",
                1,
                ["Code at https://anonymous.4open.science/r/my-paper-1234."],
            ),
        ]
    )
    facts = make_facts(
        1,
        links=[
            LinkFact(
                page=1,
                bbox=(72.0, 72.0, 250.0, 86.0),
                uri="https://anonymous.4open.science/r/my-paper-1234",
            )
        ],
        runs=[_run(1, "https://anonymous.4open.science/r/my-paper-1234", y0=72.0)],
    )
    findings = check_links(_inp(ms, facts=facts))
    assert len(findings) == 1
    assert findings[0].check_id == "anon.personal_link"
    assert findings[0].severity is Severity.OK


def test_link_in_references_ignored() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["We compare against prior work."]),
            (
                "references",
                "References",
                9,
                ["Smith 2024. https://github.com/baseline/repo"],
            ),
        ]
    )
    facts = make_facts(
        9,
        links=[
            LinkFact(
                page=9,
                bbox=(72.0, 72.0, 240.0, 86.0),
                uri="https://github.com/baseline/repo",
            )
        ],
        runs=[_run(9, "https://github.com/baseline/repo", y0=72.0)],
    )
    findings = check_links(_inp(ms, facts=facts))
    assert len(findings) == 1
    assert findings[0].check_id == "anon.personal_link"
    assert findings[0].severity is Severity.OK


def test_acknowledgements_check() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["Body text."]),
            (
                "acknowledgements",
                "Acknowledgements",
                8,
                ["Acknowledgements", "We thank Prof. Smith and NSF grant 12345."],
            ),
        ]
    )
    findings = check_acknowledgements(_inp(ms))
    _assert_locations_or_reason(findings)
    checks = [f for f in findings if f.severity is Severity.CHECK]
    assert checks
    assert all(f.check_id == "anon.acknowledgements" for f in checks)
    assert all(f.rule_url == RULES["anonymity"] for f in checks)
    assert not any(f.severity is Severity.BLOCKING for f in findings)
    assert any(loc.page == 8 for f in checks for loc in f.locations)


def test_acknowledgements_ai_disclosure_only_ok() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["Body text."]),
            (
                "acknowledgments",
                "Acknowledgments",
                8,
                [
                    "Acknowledgments",
                    "We used ChatGPT to polish grammar and clarity. "
                    "AI assistants were used solely for writing help.",
                ],
            ),
        ]
    )
    findings = check_acknowledgements(_inp(ms))
    assert len(findings) == 1
    assert findings[0].check_id == "anon.acknowledgements"
    assert findings[0].severity is Severity.OK


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_last_first_and_case_insensitive_word_boundary() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Paper Title", "DOE, JANE"]),
            ("abstract", "Abstract", 1, ["Abstract text."]),
            ("1", "Introduction", 1, ["The doe ran past McDoe and Jane Does."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    blocking = [f for f in findings if f.severity is Severity.BLOCKING]
    checks = [f for f in findings if f.severity is Severity.CHECK]
    assert len(blocking) == 1
    assert not checks


def test_last_name_alone_never_matches_even_on_front_page() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["A Study of the Doe Species"]),
            ("abstract", "Abstract", 1, ["We analyze doe behavior."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    assert len(findings) == 1
    assert findings[0].severity is Severity.OK


def test_page1_before_abstract_without_front_id_is_blocking() -> None:
    ms = make_ms(
        [
            ("header", "Title", 1, ["My Paper", "Jane Doe"]),
            ("abstract", "Abstract", 1, ["Abstract text."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    assert any(f.severity is Severity.BLOCKING for f in findings)


def test_author_name_in_metadata_fields_blocking() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Anonymous text."])])
    for field in ("author", "title", "subject", "keywords", "creator"):
        facts = make_facts(1, metadata={field: f"Submitted by Jane Doe ({field})"})
        findings = check_author_names(_inp(ms, facts=facts, authors=["Jane Doe"]))
        _assert_locations_or_reason(findings)
        blocking = [f for f in findings if f.severity is Severity.BLOCKING]
        assert blocking, f"expected BLOCKING for metadata field {field}"
        assert field in blocking[0].detail.lower()


def test_author_name_in_acknowledgements_blocking() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["Body text."]),
            ("acknowledgments", "Acknowledgments", 8, ["We thank Jane Doe for mentoring."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    blocking = [f for f in findings if f.severity is Severity.BLOCKING]
    assert blocking
    assert any(loc.page == 8 for f in blocking for loc in f.locations)


def test_author_last_name_path_segment_in_uri_flagged() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Our page is linked."])])
    facts = make_facts(
        1,
        links=[
            LinkFact(page=1, bbox=(72.0, 92.0, 200.0, 106.0), uri="https://cs.example.edu/doe/paper"),
            LinkFact(
                page=1,
                bbox=(72.0, 112.0, 200.0, 126.0),
                uri="https://cs.example.edu/does-not-match/paper",
            ),
        ],
    )
    findings = check_author_names(_inp(ms, facts=facts, authors=["Jane Doe"]))
    flagged = [f for f in findings if f.severity is Severity.CHECK]
    assert len(flagged) == 1
    assert "cs.example.edu/doe/paper" in flagged[0].detail


def test_plain_text_personal_links_in_runs_checked() -> None:
    ms = make_ms([("1", "Introduction", 1, ["See code below."])])
    hosts = [
        "https://gitlab.com/team/repo",
        "https://huggingface.co/team/model",
        "https://dropbox.com/s/abc123/data.zip",
        "https://drive.google.com/file/d/12345",
        "https://docs.google.com/document/d/999",
    ]
    facts = make_facts(
        1,
        runs=[_run(1, f"Available at {url}", y0=72.0 + i * 20.0) for i, url in enumerate(hosts)],
    )
    findings = check_links(_inp(ms, facts=facts))
    checks = [f for f in findings if f.severity is Severity.CHECK]
    assert len(checks) == len(hosts)


def test_link_on_shared_page_before_references_still_checked() -> None:
    ms = make_ms(
        [
            ("6", "Conclusion", 8, ["Code at https://github.com/org/repo."]),
            ("references", "References", 8, ["Ref 1. https://github.com/other/ref"]),
        ]
    )
    # In make_ms: first span on page 8 is y=72..86 (Conclusion), second is y=92..106 (References).
    facts = make_facts(
        8,
        links=[
            LinkFact(page=8, bbox=(72.0, 72.0, 200.0, 86.0), uri="https://github.com/org/repo"),
            LinkFact(page=8, bbox=(72.0, 92.0, 200.0, 106.0), uri="https://github.com/other/ref"),
        ],
    )
    findings = check_links(_inp(ms, facts=facts))
    checks = [f for f in findings if f.severity is Severity.CHECK]
    assert len(checks) == 1
    assert "org/repo" in checks[0].detail


def test_acknowledgements_mixed_ai_and_human_still_check() -> None:
    ms = make_ms(
        [
            ("1", "Introduction", 1, ["Body text."]),
            (
                "acknowledgements",
                "Acknowledgements",
                8,
                [
                    "We used an LLM for writing help. "
                    "This work was funded by Grant XYZ-99."
                ],
            ),
        ]
    )
    findings = check_acknowledgements(_inp(ms))
    assert len(findings) == 1
    assert findings[0].severity is Severity.CHECK


def test_no_acknowledgements_section_ok() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Body text."])])
    findings = check_acknowledgements(_inp(ms))
    assert len(findings) == 1
    assert findings[0].check_id == "anon.acknowledgements"
    assert findings[0].severity is Severity.OK


def test_nested_parens_citation_context_ignored() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous Submission"]),
            ("1", "Introduction", 1, ["Prior work (see Smith (2023) and Jane Doe) studied this."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    assert len(findings) == 1
    assert findings[0].severity is Severity.OK


def test_url_with_initial_form_in_body_not_double_reported() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous Submission"]),
            ("1", "Introduction", 2, ["Code at https://example.com/j.doe/repo."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    assert len(findings) == 1
    assert findings[0].severity is Severity.CHECK


def test_accented_author_name_in_ascii_uri_flagged() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Code available online."])])
    facts = make_facts(
        1,
        links=[
            LinkFact(
                page=1,
                bbox=(72.0, 92.0, 220.0, 106.0),
                uri="https://github.com/josegarcia/paper",
            )
        ],
    )
    findings = check_author_names(_inp(ms, facts=facts, authors=["José García"]))
    assert any(f.severity is Severity.CHECK and "josegarcia" in f.detail for f in findings)


def test_bare_personal_url_in_run_checked() -> None:
    ms = make_ms([("1", "Introduction", 1, ["See code below."])])
    facts = make_facts(1, runs=[_run(1, "See github.com/my-lab/cool-repo for code.")])
    findings = check_links(_inp(ms, facts=facts))
    assert len(findings) == 1
    assert findings[0].severity is Severity.CHECK
    assert findings[0].check_id == "anon.personal_link"


def test_single_token_author_only_not_checked() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Some text."])])
    findings = check_author_names(_inp(ms, authors=["Doe"]))
    _assert_locations_or_reason(findings)
    assert len(findings) == 1
    f = findings[0]
    assert f.check_id == "anon.author_name"
    assert f.severity is Severity.NOT_CHECKED
    assert "supply full names" in f.detail.lower()
    assert "last name alone" in f.detail.lower()
    assert "Doe" in f.detail


def test_mixed_single_token_and_full_author_reports_skipped() -> None:
    clean_ms = make_ms([("1", "Introduction", 1, ["Anonymous text."])])
    ok_findings = check_author_names(_inp(clean_ms, authors=["Doe", "Jane Smith"]))
    assert len(ok_findings) == 1
    assert ok_findings[0].severity is Severity.OK
    assert "Doe" in ok_findings[0].detail
    assert "skipped" in ok_findings[0].detail.lower()

    leaky_ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Paper Title", "Jane Smith"]),
            ("abstract", "Abstract", 1, ["Abstract text."]),
        ]
    )
    blocking_findings = check_author_names(_inp(leaky_ms, authors=["Doe", "Jane Smith"]))
    assert len(blocking_findings) == 1
    assert blocking_findings[0].severity is Severity.BLOCKING
    assert "Doe" in blocking_findings[0].detail
    assert "skipped" in blocking_findings[0].detail.lower()




def test_malformed_url_does_not_disable_anonymity_checks() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Anonymous ACL Submission"]),
            ("1", "Introduction", 1, ["See the data online."]),
        ]
    )
    facts = make_facts(
        1,
        runs=[_run(1, "See https://www.bard-scotland.com.[/doc for more.", y0=200.0)],
        links=[
            LinkFact(page=1, bbox=(72.0, 120.0, 220.0, 134.0), uri="https://www.bard-scotland.com.[/doc"),
            LinkFact(page=1, bbox=(72.0, 140.0, 220.0, 154.0), uri="https://github.com/janedoe/x"),
        ],
    )
    inp = _inp(ms, facts=facts, authors=["Jane Doe"])
    findings = check_author_names(inp) + check_links(inp)
    assert not any(f.check_id.startswith("error.") for f in findings)
    assert any(
        f.severity is Severity.CHECK and "janedoe" in f.detail for f in findings
    )


def test_malformed_url_in_run_text_is_skipped_not_fatal() -> None:
    ms = make_ms([("1", "Introduction", 1, ["Body."])])
    facts = make_facts(
        1,
        runs=[
            _run(1, "Data at https://www.bard-scotland.com.[/doc", y0=72.0),
            _run(1, "Code at https://gitlab.com/team/repo", y0=92.0),
        ],
    )
    findings = check_links(_inp(ms, facts=facts))
    assert not any(f.check_id.startswith("error.") for f in findings)
    assert len([f for f in findings if f.severity is Severity.CHECK]) == 1




def test_author_name_followed_by_affiliation_marks_matches() -> None:
    ms = make_ms(
        [
            ("front", "Front Matter", 1, ["Title", "Mina Yu1, Jane Doe2,3"]),
            ("1", "Introduction", 1, ["Text."]),
        ]
    )
    findings = check_author_names(_inp(ms, authors=["Mina Yu", "Jane Doe"]))
    detail = " ".join(f.detail for f in findings if f.severity is Severity.BLOCKING)
    assert len([f for f in findings if f.severity is Severity.BLOCKING]) == 2, detail


def _front_blocking(text: str) -> int:
    ms = make_ms([("front", "Front Matter", 1, ["Title", text]), ("1", "Intro", 1, ["Text."])])
    findings = check_author_names(_inp(ms, authors=["Jane Doe"]))
    return len([f for f in findings if f.severity is Severity.BLOCKING])


def test_name_with_star_or_dagger_matches() -> None:
    assert _front_blocking("Jane Doe*") == 1
    assert _front_blocking("Jane Doe†") == 1


def test_name_inside_longer_word_does_not_match() -> None:
    assert _front_blocking("Jane Doette") == 0
    assert _front_blocking("MJane Doe") == 0
