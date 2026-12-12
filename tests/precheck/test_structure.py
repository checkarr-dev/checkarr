from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.checks.structure import body_end, check_limitations, check_page_limit
from arrcheck.precheck.form import load_form
from arrcheck.precheck.report import Severity
from arrcheck.schemas import ParsedManuscript
from tests.precheck.builders import make_facts, make_ms


def _inp(ms: ParsedManuscript, page_limit: int = 8) -> CheckInput:
    return CheckInput(
        ms=ms,
        facts=make_facts(ms.num_pages),
        declarations=None,
        form=load_form("arr-2026"),
        page_limit=page_limit,
        authors=[],
    )


def _by_id(findings):
    return {f.check_id: f for f in findings}


def _paper(
    limitations=("limitations", "Limitations", 8), refs_page=9, extra=(), body_page=4
):
    secs = [
        ("front", "Front", 1, ["Title"]),
        ("1", "Introduction", 1, ["intro"]),
        ("2", "Method", body_page, ["method"]),
    ]
    if limitations:
        secs.append((limitations[0], limitations[1], limitations[2], ["lim text"]))
    secs.append(("references", "References", refs_page, ["refs"]))
    secs.extend(extra)
    return make_ms(secs)


def test_limitations_ok() -> None:
    f = _by_id(check_limitations(_inp(_paper())))
    assert f["structure.limitations_missing"].severity == Severity.OK
    assert f["structure.limitations_after_references"].severity == Severity.OK


def test_limitations_missing_blocking() -> None:
    f = check_limitations(_inp(_paper(limitations=None)))
    assert len(f) == 1
    assert f[0].check_id == "structure.limitations_missing"
    assert f[0].severity == Severity.BLOCKING
    assert f[0].detail


def test_limitations_run_in_title_before_references_is_check() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("1", "Introduction", 1, ["intro"]),
            ("2", "Conclusion", 7, ["We conclude.", "Limitations. Our study is small."]),
            ("references", "References", 9, ["refs"]),
        ]
    )
    f = check_limitations(_inp(ms))
    assert len(f) == 1
    assert f[0].check_id == "structure.limitations_missing"
    assert f[0].severity == Severity.CHECK
    assert "paragraph title on p. 7" in f[0].detail
    assert f[0].locations[0].page == 7
    assert f[0].locations[0].bbox is not None


def test_limitations_numbered_run_in_title_before_references_is_check() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("2", "Conclusion", 7, ["7.1 LIMITATIONS: only English."]),
            ("references", "References", 9, ["refs"]),
        ]
    )
    assert check_limitations(_inp(ms))[0].severity == Severity.CHECK


def test_limitations_word_in_sentence_stays_blocking() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("2", "Conclusion", 7, ["We discuss the limitations. of this work in passing."]),
            ("references", "References", 9, ["refs"]),
        ]
    )
    f = check_limitations(_inp(ms))
    assert f[0].severity == Severity.BLOCKING


def test_limitations_lowercase_wrapped_sentence_stays_blocking() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("2", "Conclusion", 7, ["We discuss the\nlimitations. We note that", "Done."]),
            ("references", "References", 9, ["refs"]),
        ]
    )
    f = check_limitations(_inp(ms))
    assert f[0].check_id == "structure.limitations_missing"
    assert f[0].severity == Severity.BLOCKING


def test_limitations_run_in_title_after_references_stays_blocking() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("2", "Conclusion", 7, ["We conclude."]),
            ("references", "References", 9, ["refs", "Limitations. Late paragraph."]),
        ]
    )
    f = check_limitations(_inp(ms))
    assert f[0].severity == Severity.BLOCKING


def test_limitations_run_in_title_in_front_matter_ignored() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title", "Limitations. odd front line"]),
            ("2", "Conclusion", 7, ["We conclude."]),
            ("references", "References", 9, ["refs"]),
        ]
    )
    assert check_limitations(_inp(ms))[0].severity == Severity.BLOCKING


def test_limitations_numbered_and_long_title() -> None:
    for sid, title in [("7", "7 Limitations"), ("7", "Limitations and Future Work")]:
        f = _by_id(check_limitations(_inp(_paper(limitations=(sid, title, 8)))))
        assert f["structure.limitations_missing"].severity == Severity.OK


def test_limitations_after_references_blocking() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("1", "Introduction", 1, ["intro"]),
            ("references", "References", 8, ["refs"]),
            ("limitations", "Limitations", 9, ["lim text"]),
        ]
    )
    f = _by_id(check_limitations(_inp(ms)))
    after = f["structure.limitations_after_references"]
    assert after.severity == Severity.BLOCKING
    assert [loc.page for loc in after.locations] == [9]


def test_body_section_titled_reference_based_is_not_references() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("1", "Introduction", 1, ["intro"]),
            ("5.1", "Reference-based Topic Segmentation", 4, ["segments"]),
            ("6", "Conclusion", 9, ["conclusion"]),
            ("limitations", "Limitations", 9, ["lim text"]),
            ("references", "References", 9, ["refs"]),
        ]
    )
    f = _by_id(check_limitations(_inp(ms, page_limit=9)))
    assert f["structure.limitations_after_references"].severity == Severity.OK
    assert body_end(ms) == (9, "limitations")


def test_page_limit_ok_at_8() -> None:
    f = check_page_limit(_inp(_paper(limitations=("limitations", "Limitations", 8))))
    assert f[0].severity == Severity.OK


def test_page_limit_blocking_at_9_long() -> None:
    ms = _paper(limitations=("limitations", "Limitations", 10), refs_page=11, body_page=9)
    f = check_page_limit(_inp(ms))
    assert f[0].check_id == "structure.page_limit"
    assert f[0].severity == Severity.BLOCKING
    assert [loc.page for loc in f[0].locations] == [9]


def test_page_limit_short_4() -> None:
    ms = _paper(limitations=("limitations", "Limitations", 6), refs_page=7, body_page=5)
    assert check_page_limit(_inp(ms, page_limit=4))[0].severity == Severity.BLOCKING
    ms = _paper(limitations=("limitations", "Limitations", 5), refs_page=6, body_page=4)
    assert check_page_limit(_inp(ms, page_limit=4))[0].severity == Severity.OK


def test_page_limit_not_checked_without_post_body() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("1", "Introduction", 1, ["intro"]),
            ("2", "Method", 12, ["method"]),
        ]
    )
    assert body_end(ms) is None
    f = check_page_limit(_inp(ms))
    assert [x.severity for x in f] == [Severity.NOT_CHECKED]
    assert "main text ends" in f[0].detail
    lim = check_limitations(_inp(ms))
    assert all(x.severity == Severity.NOT_CHECKED for x in lim)


def test_no_references_heading_placement_not_checked() -> None:
    ms = make_ms(
        [
            ("front", "Front", 1, ["Title"]),
            ("1", "Introduction", 1, ["intro"]),
            ("limitations", "Limitations", 5, ["lim"]),
        ]
    )
    f = _by_id(check_limitations(_inp(ms)))
    assert f["structure.limitations_missing"].severity == Severity.OK
    assert f["structure.limitations_after_references"].severity == Severity.NOT_CHECKED


def test_appendix_text_past_limit_is_fine() -> None:
    ms = _paper(
        extra=[("A", "Appendix A", 12, ["appendix"]), ("A.1", "Details", 13, ["more"])],
    )
    f = check_page_limit(_inp(ms))
    assert f[0].severity == Severity.OK
    assert body_end(ms) == (4, "limitations")
