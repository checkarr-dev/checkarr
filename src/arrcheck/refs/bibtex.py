"""Read cited references from BibTeX."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path

import bibtexparser
from bibtexparser.model import (
    DuplicateBlockKeyBlock,
    DuplicateFieldKeyBlock,
    Entry,
    String,
)

from arrcheck.refs.model import CitedRef
from arrcheck.refs.normalize import extract_arxiv_id, extract_doi, strip_markup

_YEAR_RE = re.compile(r"\d{4}")
_AND_RE = re.compile(r"\s+and\s+", re.IGNORECASE)
_BARE_ARXIV_RE = re.compile(
    r"^(?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$"
)
_URL_RE = re.compile(r"^\s*(?:https?://|www\.)", re.IGNORECASE)
_WORD_RE = re.compile(r"\w")


def _resolve(value: str, strings: dict[str, str]) -> str:
    """Resolve a raw field value: ``a # "b" # {c}`` with @string macros.

    Splits only on top-level ``#`` outside braces and quotes, so a literal ``#``
    inside an enclosed value (``{C#}``, URL fragments) is kept.
    """
    parts: list[str] = []
    depth, quoted, start = 0, False, 0
    for i, ch in enumerate(value + "#"):
        if ch in '{}"' and i and value[i - 1] == "\\":
            continue  # escaped, as bibtexparser's splitter treats it
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == '"' and depth == 0:
            quoted = not quoted
        elif ch == "#" and depth == 0 and not quoted:
            parts.append(value[start:i].strip())
            start = i + 1
    if start <= len(value):  # unbalanced delimiters: keep the value whole
        parts = [value.strip()]
    out = []
    for part in parts:
        if len(part) >= 2 and part[0] + part[-1] in ('""', "{}"):
            out.append(part[1:-1])
        else:
            out.append(strings.get(part.lower(), part))
    return "".join(out)


def _fields(entry: Entry, strings: dict[str, str]) -> dict[str, str]:
    """Lower-cased field name -> resolved value; the first of duplicates wins."""
    fields: dict[str, str] = {}
    for field in entry.fields:
        fields.setdefault(
            field.key.lower(), _resolve(str(field.value), strings).strip()
        )
    return fields


def _split_authors(text: str) -> list[str]:
    """Split on top-level ``and``; text inside braces stays whole."""
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif depth == 0:
            match = _AND_RE.match(text, i)
            if match and i > start:
                parts.append(text[start:i])
                start = i = match.end()
                continue
        i += 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _year(*texts: str) -> int | None:
    for text in texts:
        match = _YEAR_RE.search(text)
        if match:
            return int(match.group(0))
    return None


def _to_ref(entry: Entry, strings: dict[str, str]) -> CitedRef:
    f = _fields(entry, strings)
    names = _split_authors(f.get("author", ""))
    truncated = bool(names) and names[-1].lower() == "others"
    if truncated:
        names = names[:-1]
    archive = f.get("archiveprefix") or f.get("eprinttype", "")
    is_arxiv = archive.lower() == "arxiv"
    howpublished = f.get("howpublished", "")
    if _URL_RE.match(howpublished) or "\\url" in howpublished:
        howpublished = ""
    venue = f.get("booktitle") or f.get("journal") or howpublished
    venue = strip_markup(venue) if venue else ("arXiv" if is_arxiv else "")
    eprint = f.get("eprint", "")
    if eprint and (is_arxiv or _BARE_ARXIV_RE.match(eprint)):
        eprint = f"arXiv:{eprint}"
    url, doi = f.get("url", ""), f.get("doi", "")
    return CitedRef(
        key=entry.key,
        origin="bib",
        title=strip_markup(f.get("title", "")),
        authors=[a for a in map(strip_markup, names) if _WORD_RE.search(a)],
        authors_truncated=truncated,
        year=_year(f.get("year", ""), f.get("date", "")),
        venue=venue,
        doi=extract_doi(doi, url),
        arxiv_id=extract_arxiv_id(
            eprint, url, f.get("journal", ""), f.get("note", ""), doi
        ),
        raw=entry.raw or "",
        fields=f,
    )


def parse_bib(text: str, strings: dict[str, str] | None = None) -> list[CitedRef]:
    """Parse BibTeX text into cited references; raise ValueError if malformed or empty.

    As in BibTeX, duplicate entry keys and duplicate fields are tolerated: the
    first entry and the first value of a field win. ``strings`` holds @string
    macros of earlier files and receives this file's, as when BibTeX reads
    several files in order.
    """
    logger = logging.getLogger("bibtexparser")
    level = logger.level
    logger.setLevel(logging.CRITICAL)  # its 0-based line warnings duplicate our error
    try:
        library = bibtexparser.parse_string(text, parse_stack=[])
    finally:
        logger.setLevel(level)
    duplicates = (DuplicateBlockKeyBlock, DuplicateFieldKeyBlock)
    failed = [b for b in library.failed_blocks if not isinstance(b, duplicates)]
    if failed:
        start = failed[0].start_line
        line = "?" if start is None else start + 1
        raise ValueError(f"malformed BibTeX block starting at line {line}")
    if strings is None:
        strings = {}
    # Each entry uses the macros defined above it, as BibTeX reads top to bottom.
    refs: dict[str, CitedRef] = {}
    for block in library.blocks:
        if isinstance(block, DuplicateBlockKeyBlock) and isinstance(block.ignore_error_block, String):
            block = block.ignore_error_block  # a redefined macro; duplicate entries stay skipped
        if isinstance(block, String):
            strings[block.key.lower()] = _resolve(str(block.value), strings)
            continue
        entry = block.ignore_error_block if isinstance(block, DuplicateFieldKeyBlock) else block
        if isinstance(entry, Entry) and entry.key not in refs:
            refs[entry.key] = _to_ref(entry, strings)
    if not refs:
        raise ValueError("no entries")
    return list(refs.values())


def read_bib(path: Path, strings: dict[str, str] | None = None) -> list[CitedRef]:
    """Read a .bib file (UTF-8, falling back to latin-1); ``strings`` as in `parse_bib`."""
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return parse_bib(text, strings)


def read_bibs(paths: Sequence[Path]) -> list[CitedRef]:
    """Entries of several .bib files, first entry per key winning (as in BibTeX).

    Files with no entries (e.g. the comment-only ``anthology.bib`` stub of the ACL
    template) are skipped; ValueError("no entries") when none has any. @string
    macros carry over to later files.
    """
    refs: dict[str, CitedRef] = {}
    strings: dict[str, str] = {}
    for path in paths:
        try:
            file_refs = read_bib(Path(path), strings)
        except ValueError as exc:
            if str(exc) != "no entries":
                raise ValueError(f"{Path(path).name}: {exc}") from exc
            continue
        for ref in file_refs:
            refs.setdefault(ref.key, ref)
    if not refs:
        raise ValueError("no entries")
    return list(refs.values())
