"""``checkarr serve``: a local drag-and-drop page that runs the pre-check.

Binds only to 127.0.0.1; uploads stay on this machine and are deleted after each request.
Needs the ``ui`` extra (fastapi, uvicorn, python-multipart).
"""

from __future__ import annotations

import re
import tempfile
import threading
import webbrowser
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse

from arrcheck.brand import icon_uri
from arrcheck.local_llm import LocalLLM
from arrcheck.precheck.render import render_html
from arrcheck.precheck.form import form_versions
from arrcheck.precheck.run import FormNotDeclaredError, run_precheck

HOST = "127.0.0.1"
DEFAULT_PORT = 8765

_INDEX = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<link rel="icon" type="image/png" href="{icon}">
<title>CheckARR</title><style>
body{font-family:system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem}
h1{display:flex;align-items:center;gap:.4em}
#drop{border:2px dashed #888;border-radius:8px;padding:2rem;text-align:center;margin-bottom:1rem}
#drop.over{background:#eef}label{display:block;margin:.6rem 0}
.hint{color:#555;font-size:.88rem;margin:.2rem 0 .8rem 1.4rem}
</style></head><body>
<h1><img src="{icon}" width="48" height="48" alt="">CheckARR</h1>
<p>Pre-check an ARR submission PDF. Files stay on this computer.</p>
<form id="f" action="/check" method="post" enctype="multipart/form-data">
<div id="drop">Drop the paper PDF here, or
<input type="file" name="paper" id="paper" accept="application/pdf,.pdf" required></div>
<label><input type="radio" name="role" value="author" checked> I am the author</label>
<label><input type="radio" name="role" value="reviewer"> I am a reviewer</label>
<label>Author names (author mode only; separated by "," or ";") <input type="text" name="authors"></label>
<label><input type="checkbox" name="short" value="1"> Short paper (4-page limit)</label>
<label>Page limit <input type="number" name="page_limit" min="1"></label>
<label>Checklist (.json or .checklist.pdf)
<input type="file" name="checklist" accept=".json,.pdf"></label>
<label><input type="checkbox" name="check_refs" value="1"> Verify references online (opt-in)</label>
<p class="hint">Sends reference titles, IDs and unfound web links to scholarly services and cited sites; first run takes about a minute (in reviewer mode, links in references are never opened).</p>
<label>BibTeX file (.bib, optional with reference verification)
<input type="file" name="bib" accept=".bib"></label>
<label>Local LLM server (optional) <input type="text" name="llm_url" size="32"></label>
<label>LLM model <input type="text" name="llm_model"></label>
<p class="hint">The OpenAI-style address of an LLM server on this computer or your private network, for example Ollama's at port 11434 ending in /v1. It suggests checklist passages and gives an opinion on citation warnings. The model is needed if the server has several.</p>
<button type="submit">Check</button>
</form>
<script>
const d=document.getElementById("drop"),p=document.getElementById("paper");
d.addEventListener("dragover",e=>{e.preventDefault();d.classList.add("over")});
d.addEventListener("dragleave",()=>d.classList.remove("over"));
d.addEventListener("drop",e=>{e.preventDefault();d.classList.remove("over");
p.files=e.dataTransfer.files;});
document.getElementById("f").addEventListener("submit",()=>{
document.querySelector("button").textContent="Checking…";});
</script></body></html>""".replace("{icon}", icon_uri())


def _checklist_name(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".json"):
        return "checklist.json"
    if lower.endswith(".pdf"):
        return "paper.checklist.pdf"
    raise HTTPException(400, "The checklist must be a .json or .checklist.pdf file.")


def _bib_name(filename: str) -> str:
    if filename.lower().endswith(".bib"):
        return "refs.bib"
    raise HTTPException(400, "The BibTeX file must end with .bib.")


def create_app(port: int = DEFAULT_PORT) -> FastAPI:
    """The app served at ``http://127.0.0.1:<port>``; a POST from any other
    page is refused, so a web page open in the browser cannot make this one
    send requests to the local network."""
    app = FastAPI(title="CheckARR", docs_url=None, redoc_url=None, openapi_url=None)
    origins = {f"http://{HOST}:{port}", f"http://localhost:{port}"}

    @app.middleware("http")
    async def _same_origin(request: Request, call_next):
        if request.method not in ("GET", "HEAD"):
            site = request.headers.get("sec-fetch-site")
            origin = request.headers.get("origin")
            if (site is not None and site not in ("same-origin", "none")) or (
                origin is not None and origin not in origins
            ):
                return PlainTextResponse("Cross-site requests are refused.", status_code=403)
        return await call_next(request)

    @app.exception_handler(HTTPException)
    def _plain(_request, exc: HTTPException) -> PlainTextResponse:
        return PlainTextResponse(str(exc.detail), status_code=exc.status_code)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX

    @app.post("/check", response_class=HTMLResponse)
    def check(
        paper: Annotated[UploadFile, File()],
        authors: Annotated[str, Form()] = "",
        role: Annotated[str, Form()] = "author",
        short: Annotated[str, Form()] = "",
        page_limit: Annotated[str, Form()] = "",
        checklist: Annotated[UploadFile | None, File()] = None,
        check_refs: Annotated[str, Form()] = "",
        bib: Annotated[UploadFile | None, File()] = None,
        llm_url: Annotated[str, Form()] = "",
        llm_model: Annotated[str, Form()] = "",
    ) -> str:
        data = paper.file.read()
        if not data.startswith(b"%PDF"):
            raise HTTPException(400, "The uploaded paper is not a PDF file.")
        limit = None
        if page_limit.strip():
            try:
                limit = int(page_limit)
            except ValueError:
                raise HTTPException(400, "The page limit must be a whole number.") from None
        verify_refs = check_refs.strip().lower() in ("1", "true", "on")
        has_bib = bib is not None and bool(bib.filename)
        if has_bib and not verify_refs:
            raise HTTPException(
                400,
                "A BibTeX file is used only to verify references: tick "
                '"Verify references online" or remove the file.',
            )
        if llm_model.strip() and not llm_url.strip():
            raise HTTPException(400, "An LLM model needs the address of the LLM server.")
        if role not in ("author", "reviewer"):
            raise HTTPException(400, 'The role must be "author" or "reviewer".')
        reviewer = role == "reviewer"
        if reviewer and (llm_url.strip() or llm_model.strip()):
            raise HTTPException(400, "A local LLM is used only in the author view; clear the LLM fields.")
        names = [] if reviewer else [a.strip() for a in re.split(r"[,;]", authors) if a.strip()]
        stem = Path(paper.filename or "paper.pdf").stem or "paper"
        llm = None
        try:
            if llm_url.strip():
                try:
                    llm = LocalLLM(llm_url.strip(), llm_model.strip() or None)
                    llm.preflight()
                except ValueError as exc:
                    raise HTTPException(400, f"Could not use the LLM server: {exc}") from None
            with tempfile.TemporaryDirectory(prefix="checkarr-") as tmp:
                pdf_path = Path(tmp) / f"{stem}.pdf"
                pdf_path.write_bytes(data)
                checklist_path = None
                if checklist is not None and checklist.filename:
                    checklist_path = Path(tmp) / _checklist_name(checklist.filename)
                    checklist_path.write_bytes(checklist.file.read())
                bib_path = None
                if has_bib:
                    bib_path = Path(tmp) / _bib_name(bib.filename)
                    bib_path.write_bytes(bib.file.read())
                try:
                    report = run_precheck(
                        pdf_path,
                        checklist=checklist_path,
                        length="short" if short else "long",
                        page_limit=limit,
                        authors=names,
                        check_refs=verify_refs,
                        bib=bib_path,
                        mode="reviewer" if reviewer else "author",
                        llm=llm,
                    )
                    return render_html(report, pdf_path)
                except FormNotDeclaredError:
                    raise HTTPException(
                        400,
                        "The checklist file does not say which form it was filled on. Add "
                        f'"form": "<version>" at the top, one of {", ".join(form_versions())}. '
                        'Files written for the 2026 ARR form need "form": "arr-2026".',
                    ) from None
                except (ValueError, OSError) as exc:
                    raise HTTPException(400, f"Could not check this file: {exc}") from None
        finally:
            if llm is not None:
                llm.close()

    return app


def server_config(port: int = DEFAULT_PORT) -> uvicorn.Config:
    return uvicorn.Config(create_app(port), host=HOST, port=port, log_level="warning")


def serve(port: int = DEFAULT_PORT, open_browser: bool = True) -> int:
    server = uvicorn.Server(server_config(port))
    url = f"http://{HOST}:{port}/"
    print(f"CheckARR is running at {url} (press Ctrl+C to stop).")
    if open_browser:
        threading.Timer(0.8, webbrowser.open, (url,)).start()
    server.run()
    return 0
