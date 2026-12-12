"""The ``checkarr`` command: pre-check a submission PDF, or check a .bib file's references."""

from __future__ import annotations

import argparse
import re
import sys
import webbrowser
from pathlib import Path

from arrcheck.local_llm import LocalLLM
from arrcheck.precheck.checks.references import CHECK_REFS_SENDS
from arrcheck.precheck.form import form_versions
from arrcheck.precheck.render import header_text, render_html, summary_text
from arrcheck.precheck.report import report_json
from arrcheck.precheck.run import exit_code, run_bib_check, run_precheck

LLM_CONTEXT = 6000


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="checkarr",
        description="Pre-check an ARR submission PDF for desk-reject problems, or check the references"
        " of a .bib file (`checkarr --check-refs --bib refs.bib`, no PDF).",
        epilog="Run 'checkarr serve' to open a local drag-and-drop web page.",
    )
    p.add_argument("paper", type=Path, nargs="?", help="review-mode submission PDF (omit to check only --bib)")
    p.add_argument("--checklist", type=Path, help="Responsible NLP checklist (.json or .checklist.pdf)")
    p.add_argument(
        "--form",
        choices=form_versions(),
        help=(
            "checklist form (default: the form the checklist names: \"form\" in a .json, "
            "acl-2026-subset or arr-2026 for a .checklist.pdf; with no checklist, the live ARR form)"
        ),
    )
    p.add_argument("--short", action="store_true", help="short paper: 4-page limit instead of 8")
    p.add_argument("--page-limit", type=int, help="override the page limit")
    p.add_argument("--authors", help='author names, separated by "," or ";"')
    p.add_argument("--out", type=Path, help="HTML report path (default: <stem>.checkarr.html)")
    p.add_argument("--no-open", action="store_true", help="do not open the report in a browser")
    p.add_argument(
        "--check-refs",
        action="store_true",
        help=f"verify references online ({CHECK_REFS_SENDS})",
    )
    p.add_argument(
        "--bib",
        type=Path,
        action="append",
        help="BibTeX file with the references (repeatable). With a PDF, only entries cited in its"
        " reference list are checked; without one, every entry is",
    )
    p.add_argument(
        "--for",
        dest="role",
        choices=("author", "reviewer"),
        default="author",
        help="author: pre-check before submitting (default); reviewer: what CheckARR found for"
        " each question of the ARR reviewer checklist (needs a PDF)",
    )
    p.add_argument(
        "--llm",
        metavar="URL",
        help="OpenAI-style server of a local LLM (e.g. http://localhost:11434/v1 for Ollama), on this"
        " machine or the private network: suggests checklist passages and, with --check-refs, gives"
        " an opinion on each citation warning",
    )
    p.add_argument("--llm-model", metavar="NAME", help="model to use (needed if the server has several)")
    p.add_argument(
        "--llm-context",
        metavar="N",
        type=int,
        help=f"context window of the model on the LLM server, in tokens (default: {LLM_CONTEXT});"
        " it must match the server's setting",
    )
    p.add_argument("--json", action="store_true", help="print the report as JSON, write no HTML")
    return p


def _fail(message: object) -> int:
    print(f"checkarr: {message}", file=sys.stderr)
    return 1


def _serve(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="checkarr serve", description="Open a local page to pre-check PDFs by drag and drop."
    )
    p.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default: 8765)")
    p.add_argument("--no-open", action="store_true", help="do not open the page in a browser")
    args = p.parse_args(argv)
    try:
        from arrcheck.serve import serve
    except ImportError:
        return _fail('the web page needs extra packages: pip install "checkarr[ui]"')
    return serve(port=args.port, open_browser=not args.no_open)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "serve":
        return _serve(argv[1:])
    parser = _parser()
    args = parser.parse_args(argv)
    if args.paper is None and not (args.check_refs and args.bib):
        parser.error("give a PDF, or --check-refs with --bib to check only a .bib file")
    if args.paper is None and args.role == "reviewer":
        parser.error("--for needs a PDF")
    if args.paper is None:
        pdf_only = {"--checklist": args.checklist, "--form": args.form, "--short": args.short,
                    "--page-limit": args.page_limit, "--authors": args.authors,
                    "--llm-context": args.llm_context}
        for option, value in pdf_only.items():
            if value is not None and value is not False:
                parser.error(f"{option} needs a PDF; it does nothing when only a .bib file is checked")
    if args.llm is not None and args.role == "reviewer":
        parser.error("--llm cannot be used with --for reviewer")
    if args.llm is None:
        for option, value in {"--llm-model": args.llm_model, "--llm-context": args.llm_context}.items():
            if value is not None:
                parser.error(f"{option} needs --llm")
    if args.llm_context is not None and args.llm_context < 1:
        parser.error("--llm-context must be a positive number of tokens")
    authors = [a.strip() for a in re.split(r"[,;]", args.authors or "") if a.strip()]

    def progress(message: str) -> None:
        print(message, file=sys.stderr)

    llm = None
    try:
        for path in [p for p in (args.paper,) if p is not None] + (args.bib or []):
            if not path.is_file():
                raise ValueError(f"no such file: {path}")
        if args.llm is not None:
            llm = LocalLLM(args.llm, args.llm_model)
            progress(f"Using {llm.preflight()} at {llm.base_url}")
        if args.paper is None:
            report = run_bib_check(args.bib, progress=progress, llm=llm)
        else:
            report = run_precheck(
                args.paper,
                checklist=args.checklist,
                length="short" if args.short else "long",
                page_limit=args.page_limit,
                authors=authors,
                form_version=args.form,
                check_refs=args.check_refs,
                bib=args.bib,
                progress=progress,
                mode=args.role,
                llm=llm,
                llm_context=args.llm_context or LLM_CONTEXT,
            )
        code = exit_code(report)
        if args.json:
            print(report_json(report))
            return code
        named = args.paper or args.bib[0]
        out = args.out or named.with_name(f"{named.stem}.checkarr.html")
        out.write_text(render_html(report, args.paper), encoding="utf-8")
    except (ValueError, OSError) as exc:
        return _fail(exc)
    finally:
        if llm is not None:
            llm.close()

    opened = ""
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
        opened = " (opened in browser)"
    print(header_text(report))
    print(summary_text(report))
    print(f"Report: {out}{opened}. Exit code {code}.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
