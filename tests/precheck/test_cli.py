from __future__ import annotations

from pathlib import Path

import pytest

from arrcheck.cli import main
from arrcheck.precheck import run
from arrcheck.precheck.report import Report
from tests.refs.fakes import fake_sources

def test_cli_exit_codes(
    clean_pdf: Path, long_pdf: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(clean_pdf), "--no-open"]) == 0
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert lines[0].startswith("CheckARR 0.2.0 · clean.pdf · long paper · ")
    assert lines[1].startswith("BLOCKING 0 · CHECK ")
    assert "Exit code 0." in lines[2] and "clean.checkarr.html" in lines[2]
    assert (clean_pdf.parent / "clean.checkarr.html").exists()

    assert main([str(long_pdf), "--no-open"]) == 2
    assert "Exit code 2." in capsys.readouterr().out

    junk = tmp_path / "junk.pdf"
    junk.write_bytes(b"hello")
    assert main([str(junk), "--no-open"]) == 1
    assert capsys.readouterr().err.startswith("checkarr:")

    assert main([str(tmp_path / "missing.pdf"), "--no-open"]) == 1
    assert capsys.readouterr().err.startswith("checkarr:")


def test_cli_json(long_pdf: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(long_pdf), "--json"]) == 2
    out = capsys.readouterr().out
    assert '"suggestions"' in out
    assert Report.model_validate_json(out).suggestions
    assert not (long_pdf.parent / "long.checkarr.html").exists()


def test_cli_opens_browser_unless_no_open(
    clean_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)
    main([str(clean_pdf), "--out", str(clean_pdf.parent / "r.html")])
    assert len(opened) == 1 and opened[0].endswith("r.html")


def test_cli_authors_split(clean_pdf: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def fake(pdf, **kw):
        seen.update(kw)
        raise ValueError("stop")

    monkeypatch.setattr("arrcheck.cli.run_precheck", fake)
    assert main([str(clean_pdf), "--authors", "Jane Doe; Li Wei, Ann Lee", "--short"]) == 1
    assert seen["authors"] == ["Jane Doe", "Li Wei", "Ann Lee"]
    assert seen["length"] == "short" and seen["page_limit"] is None


def test_cli_form_flag(clean_pdf: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    answers = tmp_path / "answers.json"
    answers.write_text('{"form": "arr-2026", "A1": {"answer": "yes", "section": "Section 1"}}')
    main([str(clean_pdf), "--json", "--checklist", str(answers), "--form", "acl-2026-subset"])
    subset = Report.model_validate_json(capsys.readouterr().out)
    main([str(clean_pdf), "--json", "--checklist", str(answers)])
    full = Report.model_validate_json(capsys.readouterr().out)

    def unanswered(report: Report) -> int:
        return sum(f.check_id == "form.unanswered" for f in report.findings)

    assert unanswered(full) - unanswered(subset) == 6  # B1 B2 B3 B5 C1 C4 D5 added, A no longer answered
    with pytest.raises(SystemExit):
        main([str(clean_pdf), "--form", "x"])


def test_cli_bib_requires_check_refs(
    clean_pdf: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bib = tmp_path / "refs.bib"
    bib.write_text("@misc{a, title={A Title Here}}", encoding="utf-8")
    assert main([str(clean_pdf), "--json", "--bib", str(bib)]) == 1
    assert capsys.readouterr().err.startswith("checkarr:")


def test_cli_malformed_bib_exit_1(
    clean_pdf: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bib = tmp_path / "bad.bib"
    bib.write_text("@article{broken, title = {Unclosed", encoding="utf-8")
    assert main([str(clean_pdf), "--json", "--check-refs", "--bib", str(bib)]) == 1
    assert capsys.readouterr().err.startswith("checkarr:")


def test_cli_json_unchanged_without_flag(
    clean_pdf: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    assert main([str(clean_pdf), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert "references" not in data and "sent" not in data


def test_cli_check_refs_json_has_references(
    refs_pdf: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    monkeypatch.setattr(run, "default_sources", lambda cache=None: fake_sources())
    monkeypatch.setenv("CHECKARR_CACHE_DIR", str(tmp_path / "cache"))
    bib = tmp_path / "refs.bib"
    bib.write_text(
        "@inproceedings{v, title={Attention Is All You Need}, author={Vaswani, Ashish and Shazeer, Noam}, year={2017}, booktitle={NeurIPS}}",
        encoding="utf-8",
    )
    assert main([str(refs_pdf), "--json", "--check-refs", "--bib", str(bib)]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert [(r["ref"]["key"], r["status"]) for r in data["references"]] == [("v", "MATCH")]
    assert "sent" in data
    assert "Checking" in captured.err


def test_cli_bib_only_without_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    monkeypatch.setattr(run, "default_sources", lambda cache=None: fake_sources())
    monkeypatch.setenv("CHECKARR_CACHE_DIR", str(tmp_path / "cache"))
    bib = tmp_path / "refs.bib"
    bib.write_text("@misc{x, title = {Attention Is All You Need}, author = {Vaswani, Ashish}, year = {2017}}\n",
                   encoding="utf-8")
    assert main(["--check-refs", "--bib", str(bib), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [r["ref"]["key"] for r in data["references"]] == ["x"]
    assert main(["--check-refs", "--bib", str(bib), "--no-open"]) == 0
    assert (tmp_path / "refs.checkarr.html").exists()
    with pytest.raises(SystemExit):
        main(["--bib", str(bib)])  # without --check-refs there is nothing to do


@pytest.mark.parametrize(
    "option", [["--short"], ["--page-limit", "9"], ["--page-limit", "0"], ["--checklist", "c.json"], ["--authors", "A B"], ["--form", "arr-2026"],
               ["--llm-context", "8192"]]
)
def test_cli_bib_only_rejects_pdf_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], option: list[str]
) -> None:
    bib = tmp_path / "refs.bib"
    bib.write_text("@misc{x, title = {T}}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["--check-refs", "--bib", str(bib), *option])
    assert exc.value.code == 2
    assert f"{option[0]} needs a PDF" in capsys.readouterr().err


def test_cli_form_overrides_json_key(
    clean_pdf: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = tmp_path / "answers.json"
    answers.write_text('{"form": "arr-2026-10", "A1": {"answer": "yes", "section": "Section 1"}}')
    main([str(clean_pdf), "--json", "--checklist", str(answers), "--form", "arr-2026"])
    report = Report.model_validate_json(capsys.readouterr().out)
    assert any(s.item_id == "A2" for s in report.suggestions)


def test_for_reviewer_json_has_questions(long_pdf: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(long_pdf), "--for", "reviewer", "--json"]) == 0
    report = Report.model_validate_json(capsys.readouterr().out)
    assert report.mode == "reviewer"
    assert report.reviewer is not None and len(report.reviewer) == 9


def test_for_reviewer_needs_pdf(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bib = tmp_path / "refs.bib"
    bib.write_text("@misc{a, title={A}}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["--check-refs", "--bib", str(bib), "--for", "reviewer"])
    assert exc.value.code == 2
    assert "--for needs a PDF" in capsys.readouterr().err


def test_author_json_has_no_reviewer_key(long_pdf: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main([str(long_pdf), "--json"])
    assert '"reviewer"' not in capsys.readouterr().out


def test_cli_llm_options(
    clean_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import httpx

    for option in (["--llm-model", "qwen3:8b"], ["--llm-context", "4000"]):
        with pytest.raises(SystemExit) as exc:
            main([str(clean_pdf), "--no-open", *option])
        assert exc.value.code == 2
        assert "--llm" in capsys.readouterr().err

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("checked before the LLM server was accepted")

    monkeypatch.setattr("arrcheck.cli.run_precheck", forbidden)
    assert main([str(clean_pdf), "--no-open", "--llm", "http://8.8.8.8/v1"]) == 1
    assert "this machine or the private network" in capsys.readouterr().err

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    real_client = httpx.Client
    monkeypatch.setattr(
        "arrcheck.local_llm.httpx.Client",
        lambda **kw: real_client(**{**kw, "transport": httpx.MockTransport(refused)}),
    )
    monkeypatch.setenv("CHECKARR_CACHE_DIR", str(tmp_path / "cache"))
    assert main([str(clean_pdf), "--no-open", "--llm", "http://localhost:9/v1"]) == 1
    assert "cannot reach LLM server at http://localhost:9/v1" in capsys.readouterr().err


def test_cli_llm_run(
    clean_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    import httpx

    from tests.precheck.test_run import llm_transport

    posts: list[str] = []
    real_client = httpx.Client
    monkeypatch.setattr(
        "arrcheck.local_llm.httpx.Client",
        lambda **kw: real_client(**{**kw, "transport": llm_transport(posts)}),
    )
    monkeypatch.setenv("CHECKARR_CACHE_DIR", str(tmp_path / "cache"))
    args = [str(clean_pdf), "--llm", "http://localhost:11434/v1", "--llm-context", "3000"]
    assert main([*args, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["llm"]["model"] == "qwen3:8b" and data["llm"]["calls"] == len(posts) > 0
    assert main([*args, "--no-open"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "LLM: qwen3:8b at http://localhost:11434/v1, 0 calls, 0 failed"  # cached


def test_cli_llm_context_too_small(
    clean_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import httpx

    from tests.precheck.test_run import llm_transport

    posts: list[str] = []
    real_client = httpx.Client
    monkeypatch.setattr(
        "arrcheck.local_llm.httpx.Client",
        lambda **kw: real_client(**{**kw, "transport": llm_transport(posts)}),
    )
    monkeypatch.setenv("CHECKARR_CACHE_DIR", str(tmp_path / "cache"))
    args = [str(clean_pdf), "--no-open", "--llm", "http://localhost:11434/v1", "--llm-context", "1500"]
    assert main(args) == 1
    err = capsys.readouterr().err
    assert "too small" in err and "use a context above" in err
    assert posts == []


def test_for_reviewer_refuses_llm(clean_pdf: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([str(clean_pdf), "--for", "reviewer", "--llm", "http://localhost:11434/v1"])
    assert exc.value.code == 2
    assert "--llm cannot be used with --for reviewer" in capsys.readouterr().err
