"""Run every check on a submission PDF and assemble the report."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path
from typing import Literal

from arrcheck import __version__
from arrcheck.local_llm import LocalLLM
from arrcheck.pdf_parser import parse_manuscript
from arrcheck.precheck.checks import (
    Check,
    CheckInput,
    RefsInput,
    anonymity,
    form,
    hidden,
    layout,
    references,
    structure,
)
from arrcheck.precheck.checks.references import reference_findings
from arrcheck.precheck.form import (
    declared_form_version,
    default_form_version,
    form_versions,
    load_declarations,
    load_form,
    load_reviewer_form,
)
from arrcheck.precheck.llm_suggest import check_context, llm_suggest
from arrcheck.precheck.pdf_facts import read_pdf_facts
from arrcheck.precheck.report import Finding, Report, Severity, Suggestion, exit_code
from arrcheck.precheck.reviewer import reviewer_questions
from arrcheck.precheck.suggest import human_participant_mentions, participant_findings, suggest
from arrcheck.refs.bibtex import read_bibs
from arrcheck.refs.cache import ResponseCache, default_cache_dir
from arrcheck.refs.links import LinkChecker, Links
from arrcheck.refs.llm_opinion import add_opinions
from arrcheck.refs.model import CitedRef, ReferenceResult, SentQuery
from arrcheck.refs.pdf_refs import pdf_references
from arrcheck.refs.sources import default_sources
from arrcheck.refs.sources.base import Source
from arrcheck.refs.verify import pair_bib_with_pdf, verify_references

__all__ = ["CHECKS", "MAX_BIB_ENTRIES", "FormNotDeclaredError", "exit_code", "run_bib_check", "run_precheck"]

log = logging.getLogger(__name__)

PAGE_LIMITS = {"long": 8, "short": 4}
ACLPUBCHECK = "https://github.com/acl-org/aclpubcheck"
# More entries than this is the ACL Anthology export (~10^5 entries), not the
# author's own references: looking them all up would take days.
MAX_BIB_ENTRIES = 5000

# Order here is the order of findings in the report.
CHECKS: list[Check] = [
    structure.check_limitations,
    structure.check_page_limit,
    anonymity.check_author_names,
    anonymity.check_metadata,
    anonymity.check_links,
    anonymity.check_acknowledgements,
    hidden.check_hidden_text,
    hidden.check_leftovers,
    layout.check_appendix_columns,
    form.check_form,
    references.check_references,
]


def _not_checked(check_id: str, title: str, detail: str, rule_url: str | None = None) -> Finding:
    return Finding(
        check_id=check_id,
        severity=Severity.NOT_CHECKED,
        title=title,
        detail=detail,
        rule_url=rule_url,
    )


def _run_check(check: Check, inp: CheckInput) -> list[Finding]:
    try:
        return check(inp)
    except Exception as exc:
        name = getattr(check, "__name__", repr(check))
        log.exception("check %s failed", name)
        return [
            _not_checked(
                f"error.{name.removeprefix('check_')}",
                f"Check {name} could not run",
                f"{type(exc).__name__}: {exc}",
            )
        ]


def _llm_failed(what: str, exc: Exception) -> Finding:
    return _not_checked("error.llm", f"The local LLM {what} could not run", f"{type(exc).__name__}: {exc}")


def _with_opinions(
    results: list[ReferenceResult] | None, llm: LocalLLM | None, findings: list[Finding]
) -> list[ReferenceResult] | None:
    """``results`` with the LLM's opinion on each warning; a crash keeps them as they are."""
    if llm is None or not results:
        return results
    try:
        return add_opinions(results, llm)
    except Exception as exc:
        log.exception("local LLM opinions failed")
        findings.append(_llm_failed("opinions on citation warnings", exc))
        return results


def _bib_paths(bib: Path | Sequence[Path] | None) -> list[Path]:
    if bib is None:
        return []
    return [Path(bib)] if isinstance(bib, (str, Path)) else [Path(p) for p in bib]


def _lookup(
    pairs: Callable[[], tuple[list[CitedRef], list[CitedRef]]],
    sources: Sequence[Source] | None,
    links: Links | None,
    progress: Callable[[str], None] | None,
    *,
    from_pdf: bool,
    open_links: bool = True,
) -> tuple[list[ReferenceResult], list[SentQuery], int, RefsInput]:
    """Verify the references ``pairs()`` returns as (to verify, not cited).

    A crash, also while reading the references, keeps the queries sent so far and
    becomes ``RefsInput.error``. Without ``open_links`` no link is opened.
    """
    if not open_links:
        links = None
    if sources is None:
        cache = ResponseCache(default_cache_dir())
        sources = default_sources(cache)
        if open_links and links is None:
            links = LinkChecker(cache=cache)
    # Everything that sends requests, for the counts after a crash.
    senders = [*sources, *([links] if links is not None else [])]
    before = [(s.requests, len(s.sent)) for s in senders]
    try:
        to_verify, not_cited = pairs()
        outcome = verify_references(to_verify, sources, links=links, log=progress)
    except Exception as exc:
        log.exception("reference lookup failed")
        pairs = list(zip(senders, before, strict=True))
        sent = [q for s, (_, n_sent) in pairs for q in s.sent[n_sent:]]
        calls = sum(s.requests - n_req for s, (n_req, _) in pairs)
        return [], sent, calls, RefsInput(results=[], not_cited=[], error=f"{type(exc).__name__}: {exc}",
                                          from_pdf=from_pdf, links_opened=open_links)
    return outcome.results, outcome.sent, outcome.requests, RefsInput(
        results=outcome.results, not_cited=not_cited, from_pdf=from_pdf, links_opened=open_links)


def run_bib_check(
    bib: Path | Sequence[Path],
    *,
    sources: Sequence[Source] | None = None,
    links: Links | None = None,
    progress: Callable[[str], None] | None = None,
    llm: LocalLLM | None = None,
) -> Report:
    """Look up every entry of the ``.bib`` files, with no PDF. Raises ValueError for
    unreadable input or more than ``MAX_BIB_ENTRIES`` entries. With ``llm`` each
    citation warning gets the LLM's opinion."""
    start = time.monotonic()
    paths = _bib_paths(bib)
    if not paths:
        raise ValueError("no .bib file given")
    refs = read_bibs(paths)
    if len(refs) > MAX_BIB_ENTRIES:
        raise ValueError(
            f"the .bib files hold {len(refs)} entries, more than {MAX_BIB_ENTRIES}: this looks like the"
            " full ACL Anthology export; pass only the entries you cite"
        )
    results, sent, calls, refs_input = _lookup(lambda: (refs, []), sources, links, progress, from_pdf=False)
    findings = reference_findings(refs_input)
    results = _with_opinions(results, llm, findings)
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return Report(
        paper=", ".join(p.name for p in paths),
        source_sha256=digest.hexdigest(),
        tool_version=__version__,
        mode="author",
        length=None,
        findings=findings,
        runtime_s=round(time.monotonic() - start, 3),
        network_calls=calls,
        references=results,
        sent=sent,
        llm=llm.run_info() if llm is not None else None,
    )


class FormNotDeclaredError(ValueError):
    """The checklist file does not name the form it was filled on."""


def _resolve_form_version(checklist: Path | None) -> str:
    """The form ``checklist`` declares, or the default form when no checklist is given."""
    if checklist is None:
        return default_form_version()
    declared = declared_form_version(checklist)
    if declared is None:
        raise FormNotDeclaredError(
            f"{checklist}: the checklist file does not say which form it was filled on; "
            f'add "form": "<version>" at the top (one of {", ".join(form_versions())}), '
            'or pass --form. Files written for the 2026 ARR form need "form": "arr-2026".'
        )
    return declared


def run_precheck(
    pdf: Path,
    *,
    checklist: Path | None = None,
    length: Literal["long", "short"] = "long",
    page_limit: int | None = None,
    authors: list[str] | None = None,
    form_version: str | None = None,
    check_refs: bool = False,
    bib: Path | Sequence[Path] | None = None,
    sources: Sequence[Source] | None = None,
    links: Links | None = None,
    progress: Callable[[str], None] | None = None,
    mode: Literal["author", "reviewer"] = "author",
    llm: LocalLLM | None = None,
    llm_context: int = 6000,
) -> Report:
    """Run every check on ``pdf``. Raises ValueError for unreadable inputs.

    ``form_version`` (``--form``) overrides the form ``checklist`` says it was filled on;
    with no checklist it defaults to the newest author form.
    With ``check_refs`` the references (from the ``bib`` files and the PDF's reference
    list) are looked up in ``sources`` and the links of unfound web-page
    references opened with ``links`` (default for both, when ``sources`` is
    None: the live services).
    In ``reviewer`` mode no link is opened, no checklist suggestion is made, and the
    findings are grouped by the questions of the reviewer checklist.
    With ``llm`` (preflighted) the LLM also suggests checklist passages, one call
    per section chunk sized to its ``llm_context``-token context window, and gives
    an opinion on each citation warning. LLM calls are not counted in ``network_calls``.
    """
    if _bib_paths(bib) and not check_refs:
        raise ValueError("--bib requires --check-refs")
    if llm is not None and mode == "reviewer":
        raise ValueError("a local LLM cannot be used in reviewer mode")
    start = time.monotonic()
    pdf = Path(pdf)
    if form_version is None:
        form_version = _resolve_form_version(checklist)
    form_spec = load_form(form_version)
    if llm is not None:
        check_context(form_spec, llm_context)
    declarations = load_declarations(checklist, form_spec) if checklist is not None else None
    facts = read_pdf_facts(pdf)
    ms = parse_manuscript(pdf, pdf.stem)
    inp = CheckInput(
        ms=ms,
        facts=facts,
        declarations=declarations,
        form=form_spec,
        page_limit=page_limit if page_limit is not None else PAGE_LIMITS[length],
        authors=list(authors or []),
        links_opened=mode == "author",
    )
    results: list[ReferenceResult] | None = None
    sent: list[SentQuery] | None = None
    network_calls = 0
    if check_refs:
        bib_refs = read_bibs(_bib_paths(bib)) if _bib_paths(bib) else []
        results, sent, network_calls, refs = _lookup(
            lambda: pair_bib_with_pdf(bib_refs, pdf_references(ms, pdf)), sources, links, progress,
            from_pdf=True, open_links=mode == "author",
        )
        inp = replace(inp, references=refs)
    findings: list[Finding] = []
    for check in CHECKS:
        findings.extend(_run_check(check, inp))
    suggestions: list[Suggestion] = []
    if mode == "author":
        try:
            suggestions = suggest(ms, form_spec, pdf_path=pdf)
            findings += participant_findings(suggestions, human_participant_mentions(ms), form_spec)
        except Exception as exc:
            log.exception("checklist suggestions failed")
            suggestions = []
            findings.append(
                _not_checked(
                    "error.suggest",
                    "Checklist suggestions could not run",
                    f"{type(exc).__name__}: {exc}",
                )
            )
    if llm is not None and suggestions:
        try:
            by_id = llm_suggest(
                ms, form_spec, llm, pdf_path=pdf, context_tokens=llm_context, progress=progress
            )
            suggestions = [
                s.model_copy(update={"llm": by_id[s.item_id]}) if s.item_id in by_id else s
                for s in suggestions
            ]
        except Exception as exc:
            log.exception("local LLM suggestions failed")
            findings.append(_llm_failed("checklist suggestions", exc))
    results = _with_opinions(results, llm, findings)
    findings.append(
        _not_checked(
            "not_checked.fonts",
            "Fonts and margins",
            "Not checked here; run aclpubcheck for font, margin and style rules.",
            ACLPUBCHECK,
        )
    )
    if mode == "author":
        findings.append(_not_checked(
            "not_checked.suggestion_depth",
            "Depth of checklist suggestions",
            "Suggestions come from keyword and section search; whether a passage fully "
            "answers a question is not judged.",
        ))
    with pdf.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    return Report(
        paper=pdf.name,
        source_sha256=digest,
        tool_version=__version__,
        mode=mode,
        length=length,
        findings=findings,
        runtime_s=round(time.monotonic() - start, 3),
        network_calls=network_calls,
        suggestions=suggestions,
        references=results,
        sent=sent,
        reviewer=reviewer_questions(load_reviewer_form(), findings, ms) if mode == "reviewer" else None,
        llm=llm.run_info() if llm is not None else None,
    )
