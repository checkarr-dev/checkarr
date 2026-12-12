from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient  # noqa: E402

from arrcheck.serve import create_app, server_config  # noqa: E402
from tests.precheck.conftest import build_pdf  # noqa: E402


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def test_index_has_file_input(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert 'type="file"' in r.text
    assert '<h1><img src="data:image/png;base64,' in r.text
    assert '<link rel="icon" type="image/png" href="data:image/png;base64,' in r.text
    assert "http://" not in r.text and "https://" not in r.text


def test_check_returns_report(client: TestClient, tmp_path: Path) -> None:
    pdf = build_pdf(
        tmp_path / "clean.pdf",
        {1: "1 Introduction", 3: "2 Method", 5: "Limitations", 6: "References"},
        6,
    )
    r = client.post(
        "/check",
        files={"paper": ("clean.pdf", pdf.read_bytes(), "application/pdf")},
        data={"authors": "Jane Doe", "page_limit": ""},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/html")
    assert '<p class="summary">BLOCKING 0 · CHECK ' in r.text


def test_check_rejects_non_pdf(client: TestClient) -> None:
    r = client.post("/check", files={"paper": ("x.pdf", b"hello", "application/pdf")})
    assert r.status_code == 400
    assert "not a PDF" in r.text


def test_server_binds_localhost() -> None:
    config = server_config(port=9999)
    assert config.host == "127.0.0.1" and config.port == 9999


def test_cli_serve_missing_deps(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    import builtins

    from arrcheck.cli import main

    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith(("fastapi", "uvicorn")):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    monkeypatch.delitem(__import__("sys").modules, "arrcheck.serve", raising=False)
    assert main(["serve", "--no-open"]) == 1
    assert "checkarr[ui]" in capsys.readouterr().err


def test_check_refs_via_serve(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pymupdf

    from arrcheck.precheck import run
    from tests.refs.fakes import fake_sources

    pdf = tmp_path / "refs.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "1 Introduction", fontname="hebo", fontsize=13)
    page.insert_text((72, 130), "Body paragraph text here.", fontname="helv", fontsize=10)
    page.insert_text((72, 160), "Limitations", fontname="hebo", fontsize=13)
    page.insert_text((72, 190), "Some limitations.", fontname="helv", fontsize=10)
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "References", fontname="hebo", fontsize=13)
    page.insert_text(
        (72, 130),
        "Ashish Vaswani and Noam Shazeer. 2017. Attention is all you need.",
        fontname="helv",
        fontsize=10,
    )
    page.insert_text((82, 144), "In Proceedings of NeurIPS.", fontname="helv", fontsize=10)
    doc.save(pdf)
    doc.close()

    monkeypatch.setattr(run, "default_sources", lambda cache=None: fake_sources())
    monkeypatch.setenv("CHECKARR_CACHE_DIR", str(tmp_path / "cache"))
    bib = b"@inproceedings{v, title={Attention Is All You Need}, author={Vaswani, Ashish and Shazeer, Noam}, year={2017}, booktitle={NeurIPS}}"
    r = client.post(
        "/check",
        files={
            "paper": ("refs.pdf", pdf.read_bytes(), "application/pdf"),
            "bib": ("refs.bib", bib, "text/plain"),
        },
        data={"check_refs": "1"},
    )
    assert r.status_code == 200, r.text
    assert '<section class="refs"><h2>References (1)</h2>' in r.text


@pytest.mark.parametrize("check_refs", [None, "", "0", "off"])
def test_bib_without_check_refs_rejected(
    client: TestClient, tmp_path: Path, check_refs: str | None
) -> None:
    pdf = build_pdf(
        tmp_path / "clean.pdf",
        {1: "1 Introduction", 2: "Limitations", 3: "References"},
        3,
    )
    r = client.post(
        "/check",
        files={
            "paper": ("clean.pdf", pdf.read_bytes(), "application/pdf"),
            "bib": ("refs.bib", b"@misc{a, title={X}}", "text/plain"),
        },
        data={} if check_refs is None else {"check_refs": check_refs},
    )
    assert r.status_code == 400
    assert 'tick "Verify references online"' in r.text
    assert "--check-refs" not in r.text


def test_check_refs_off_values_do_not_verify(client: TestClient, tmp_path: Path) -> None:
    pdf = build_pdf(
        tmp_path / "clean.pdf",
        {1: "1 Introduction", 2: "Limitations", 3: "References"},
        3,
    )
    r = client.post(
        "/check",
        files={"paper": ("clean.pdf", pdf.read_bytes(), "application/pdf")},
        data={"check_refs": "0"},
    )
    assert r.status_code == 200, r.text
    assert '<section class="refs">' not in r.text
    assert "rerun with --check-refs" in r.text


def test_reviewer_role_ignores_authors(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arrcheck import serve
    from arrcheck.precheck.report import Severity

    reports = []
    real = serve.run_precheck

    def spy(*args, **kw):
        reports.append(real(*args, **kw))
        return reports[-1]

    monkeypatch.setattr(serve, "run_precheck", spy)
    pdf = build_pdf(tmp_path / "clean.pdf", {1: "1 Introduction", 2: "Limitations", 3: "References"}, 3)
    r = client.post(
        "/check",
        files={"paper": ("clean.pdf", pdf.read_bytes(), "application/pdf")},
        data={"role": "reviewer", "authors": "Jane Doe"},
    )
    assert r.status_code == 200, r.text
    (report,) = reports
    assert report.mode == "reviewer"
    names = [f for f in report.findings if f.check_id == "anon.author_name"]
    assert names and all(f.severity is Severity.NOT_CHECKED for f in names)


def test_checklist_without_form_key_explains_the_fix(client: TestClient, tmp_path: Path) -> None:
    from arrcheck.precheck.form import form_versions

    pdf = build_pdf(tmp_path / "clean.pdf", {1: "1 Introduction", 2: "Limitations", 3: "References"}, 3)
    r = client.post(
        "/check",
        files={
            "paper": ("clean.pdf", pdf.read_bytes(), "application/pdf"),
            "checklist": ("answers.json", b'{"B6": {"answer": "yes"}}', "application/json"),
        },
    )
    assert r.status_code == 400
    assert '"form": "<version>"' in r.text
    assert all(v in r.text for v in form_versions())
    assert "checkarr-" not in r.text and "--form" not in r.text


def test_serve_llm_fields(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from tests.precheck.test_run import llm_transport

    posts: list[str] = []
    real_client = httpx.Client
    monkeypatch.setattr(
        "arrcheck.local_llm.httpx.Client",
        lambda **kw: real_client(**{**kw, "transport": llm_transport(posts)}),
    )
    monkeypatch.setenv("CHECKARR_CACHE_DIR", str(tmp_path / "cache"))
    pdf = build_pdf(tmp_path / "clean.pdf", {1: "1 Introduction", 2: "Limitations", 3: "References"}, 3)
    files = {"paper": ("clean.pdf", pdf.read_bytes(), "application/pdf")}

    r = client.post("/check", files=files,
                    data={"llm_url": "http://localhost:11434/v1", "llm_model": "qwen3:8b"})
    assert r.status_code == 200, r.text
    assert f"LLM: qwen3:8b at http://localhost:11434/v1, {len(posts)} calls, 0 failed" in r.text
    assert posts

    posts.clear()
    r = client.post("/check", files=files, data={"llm_url": " ", "llm_model": ""})
    assert r.status_code == 200, r.text
    assert "LLM:" not in r.text and not posts

    r = client.post("/check", files=files, data={"llm_url": "http://8.8.8.8/v1"})
    assert r.status_code == 400
    assert "this machine or the private network" in r.text

    r = client.post("/check", files=files, data={"llm_model": "qwen3:8b"})
    assert r.status_code == 400
    assert "LLM server" in r.text


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://127.0.0.1:9999"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site", "Origin": "http://127.0.0.1:8765"},
    ],
)
def test_check_refuses_cross_origin_posts(client: TestClient, headers: dict[str, str]) -> None:
    r = client.post(
        "/check",
        files={"paper": ("x.pdf", b"%PDF-1.4", "application/pdf")},
        data={"llm_url": "http://localhost:11434/v1"},
        headers=headers,
    )
    assert r.status_code == 403


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "http://127.0.0.1:8765", "Sec-Fetch-Site": "same-origin"},
        {"Origin": "http://localhost:8765"},
        {"Sec-Fetch-Site": "none"},
    ],
)
def test_check_accepts_same_origin_posts(client: TestClient, headers: dict[str, str]) -> None:
    r = client.post("/check", files={"paper": ("x.pdf", b"hello", "application/pdf")}, headers=headers)
    assert r.status_code == 400  # reached the PDF check


def test_allowed_origin_follows_port() -> None:
    client = TestClient(create_app(port=9000))
    files = {"paper": ("x.pdf", b"hello", "application/pdf")}
    assert client.post("/check", files=files, headers={"Origin": "http://127.0.0.1:9000"}).status_code == 400
    assert client.post("/check", files=files, headers={"Origin": "http://127.0.0.1:8765"}).status_code == 403
