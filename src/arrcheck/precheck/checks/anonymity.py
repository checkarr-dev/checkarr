"""Anonymity pre-checks for ARR submissions."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import SplitResult, unquote, urlsplit

from arrcheck.precheck.checks import CheckInput
from arrcheck.precheck.report import RULES, Finding, Location, Severity
from arrcheck.schemas import BBox, ParsedManuscript, TextSpan

_ANON_RULE = RULES["anonymity"]
_NO_AUTHORS_HINT = "pass --authors to search for your names; they never leave your machine"

_AUTHOR_METADATA_FIELDS = frozenset({"author", "title", "subject", "keywords", "creator"})
_PERSONAL_HOSTS = frozenset(
    {
        "github.com",
        "gitlab.com",
        "huggingface.co",
        "dropbox.com",
        "drive.google.com",
        "docs.google.com",
        # user pages: the subdomain is the account name
        "github.io",
        "gitlab.io",
    }
)
_EXEMPT_HOSTS = frozenset({"anonymous.4open.science"})

_REFERENCES_RE = re.compile(r"^(?:references|bibliography)\b", re.IGNORECASE)
_ACKNOWLEDGEMENTS_RE = re.compile(r"\backnowledg(?:e)?ments?\b", re.IGNORECASE)
_ACK_HEADING_PREFIX_RE = re.compile(r"^\s*acknowledg(?:e)?ments?\s*[:.]?\s*", re.IGNORECASE)

_ET_AL_RE = re.compile(r"\bet\s+al\.", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?:[a-z]\b)?(?!\d)")

_SCHEME_URL_RE = re.compile(r"https?://[^\s<>\"')\]}]+", re.IGNORECASE)
_BARE_PERSONAL_URL_RE = re.compile(
    r"(?<![/@\w])(?:www\.)?"
    r"(?:(?:github\.com|gitlab\.com|huggingface\.co|dropbox\.com|drive\.google\.com|docs\.google\.com)"
    r"/[^\s<>\"')\]}]+"
    r"|[\w-]+\.git(?:hub|lab)\.io(?:/[^\s<>\"')\]}]*)?)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_TRAILING_URL_PUNCT = ".,;:!?)'\"]}"

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\bDr)(?<!\bProf)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bet\sal)"
    r"(?<=[.!?])\s+"
)
_AI_DIRECT_RE = re.compile(
    r"\b(?:chatgpt|ai\s+assistants?|ai\s+(?:writing|editing|proofreading|language)\s+"
    r"(?:tools?|help|assistance|aids?))\b",
    re.IGNORECASE,
)
_AI_ENTITY_RE = re.compile(
    r"\b(?:llms?|large\s+language\s+models?|gpt(?:-[345]\w*)?|claude|gemini|copilot|"
    r"generative\s+ai|ai\s+tools?)\b",
    re.IGNORECASE,
)
_WRITING_HELP_RE = re.compile(
    r"\b(?:writ(?:e|ing)|edit(?:ing)?|copy-?edit(?:ing)?|proofread(?:ing)?|polish(?:ing)?|"
    r"grammar|language|prose|phrasing|clarity|rephras(?:e|ing)|refin(?:e|ing)|draft(?:ing)?|"
    r"latex|formatting|writing\s+(?:help|assistance)|coding\s+(?:help|assistance))\b",
    re.IGNORECASE,
)
_FUNDING_OR_GRANT_RE = re.compile(
    r"\b(?:grant|funded|funding|supported\s+by|fellowship|scholarship|award|sponsor)\b",
    re.IGNORECASE,
)
# A link counts as the paper's own when its sentence presents it so. Strong cues hold in any
# section; weak cues ("available at", "the code is released at") also describe third-party
# resources in Related Work.
_OWN_WORK_STRONG_RE = re.compile(
    r"\b(?:our|my)\s+(?:[\w-]+\s+){0,2}?(?:code|data|datasets?|models?|implementation|benchmark|"
    r"corpus|repository|resources?|tool|toolkit|project\s+page|checkpoints?)\b"
    r"|\bwe\s+(?:[\w-]+\s+){0,2}?(?:releas(?:e|ing)|open[- ]?sourc(?:e|ing)|publish(?:ing)?|"
    r"make\b[^.]{0,80}?\bavailable)\b"
    r"|^\W*\d*\W*(?:source\s+)?(?:code|data|datasets?|models?|resources?|project\s+page|"
    r"checkpoints?|implementation|repository|repo|git[hl]ub|hugging\s*face|demo|website|"
    r"homepage)"
    r"(?:\s+and\s+\w+)?\s*(?:(?:is|are)\s+)?(?:(?:publicly\s+)?available\s+)?(?::|at\b)",
    re.IGNORECASE,
)
_OWN_WORK_WEAK_RE = re.compile(
    r"\bavailable\s+(?:at|from|on|via)\b"
    r"|\bcan\s+be\s+(?:found|accessed|downloaded|obtained)\s+(?:at|here|from|on|via)\b"
    r"|\b(?:is|are)\s+(?:\w+\s+)?(?:released|hosted|accessible|open[- ]?sourced|shared)\s+"
    r"(?:at|on|from|via|in)\b"
    r"|\bwe\s+(?:[\w-]+\s+){0,2}?(?:provid(?:e|ing)|shar(?:e|ing)|host(?:ing)?|upload(?:ing)?)\s+"
    r"(?:(?:a|an|the|our|all)\s+)?(?:[\w-]+\s+){0,2}?(?:code(?:\s*base)?|data|datasets?|"
    r"implementation|checkpoints?|models?|benchmark|repository|repo|demo|weights)\b"
    r"|^\W*see\s+\S+\s+for\s+(?:the\s+)?(?:code|data|implementation|checkpoints?)\b",
    re.IGNORECASE,
)
# "See U for code" names the resource after the link; every other cue must end before it.
_SEE_URL_FOR_RE = re.compile(
    r"^\W*see\s+\S+\s+for\s+(?:the\s+)?(?:code|data|implementation|checkpoints?)\b",
    re.IGNORECASE,
)
_RELATED_WORK_RE = re.compile(
    r"\b(?:related|prior|previous)\s+work\b|\bliterature\s+review\b", re.IGNORECASE
)
_SENTENCE_END_RE = re.compile(r"[.!?]\s+")
# A text block touching a link's box (PDF coordinates, points) is the text the link sits in.
_TOUCH_PT = 2.0
# Own links on the first two pages sit in the abstract, the introduction or a title footnote.
_FRONT_PAGES = 2


@dataclass(frozen=True)
class _AuthorPattern:
    raw: str
    last_forms: frozenset[str]
    text_re: re.Pattern[str]
    uri_concat_re: re.Pattern[str]


def _ascii_fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _is_references_section(section_id: str, section_title: str) -> bool:
    sid = section_id.strip().casefold()
    if sid in {"references", "bibliography"} or sid.startswith(("references-", "bibliography-")):
        return True
    return bool(_REFERENCES_RE.match(section_title.strip()))


def _is_acknowledgements_section(section_id: str, section_title: str) -> bool:
    return bool(
        _ACKNOWLEDGEMENTS_RE.search(section_id) or _ACKNOWLEDGEMENTS_RE.search(section_title)
    )


def _is_abstract_section(section_id: str, section_title: str) -> bool:
    sid = section_id.strip().casefold()
    title = section_title.strip().casefold()
    return sid == "abstract" or sid.startswith("abstract-") or title == "abstract"


def _bbox_distance(a: BBox, b: BBox) -> float:
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy)


def _is_in_references(ms: ParsedManuscript, page: int, bbox: BBox) -> bool:
    page_spans = [sp for sp in ms.spans if sp.page == page]
    if page_spans:
        ref_flags = [_is_references_section(sp.section_id, sp.section_title) for sp in page_spans]
        if all(ref_flags):
            return True
        if not any(ref_flags):
            return False
        bbox_mid_y = (bbox[1] + bbox[3]) / 2.0
        closest = min(
            page_spans,
            key=lambda sp: (
                _bbox_distance(bbox, sp.bbox),
                abs(bbox_mid_y - (sp.bbox[1] + sp.bbox[3]) / 2.0),
            ),
        )
        return _is_references_section(closest.section_id, closest.section_title)

    earlier_spans = [sp for sp in ms.spans if sp.page < page]
    if earlier_spans:
        last_span = max(earlier_spans, key=lambda sp: sp.reading_order)
        return _is_references_section(last_span.section_id, last_span.section_title)

    earlier_sections = [sec for sec in ms.sections if sec.start_page <= page]
    if earlier_sections:
        last_sec = earlier_sections[-1]
        return _is_references_section(last_sec.section_id, last_sec.title)
    return False


def _join_tokens_re(tokens: list[str]) -> str:
    return r"\s+".join(re.escape(tok) for tok in tokens)


def _compile_author(raw_name: str) -> _AuthorPattern | None:
    cleaned = " ".join(raw_name.split())
    if not cleaned:
        return None

    if "," in cleaned:
        last_part, _, rest = cleaned.partition(",")
        last_tokens = last_part.split()
        first_tokens = rest.split()
        if not last_tokens or not first_tokens:
            return None
        first = first_tokens[0]
        middle = first_tokens[1:]
        last = " ".join(last_tokens)
    else:
        tokens = cleaned.split()
        if len(tokens) < 2:
            # Last name alone never matches.
            return None
        first = tokens[0]
        middle = tokens[1:-1]
        last = tokens[-1]

    first_clean = first.rstrip(".")
    if not first_clean:
        return None
    initial = first_clean[0]

    branches: set[str] = {
        _join_tokens_re([first, *middle, last]),
        rf"{re.escape(initial)}\.\s*{re.escape(last)}",
        rf"{re.escape(last)},\s+{re.escape(first)}",
    }
    if middle:
        branches.add(_join_tokens_re([first, last]))
        branches.add(rf"{re.escape(initial)}\.\s*{_join_tokens_re([*middle, last])}")
        branches.add(rf"{re.escape(last)},\s+{_join_tokens_re([first, *middle])}")
        branches.add(rf"{_join_tokens_re([*middle, last])},\s+{re.escape(first)}")
        mid_initials = [rf"{re.escape(m[0])}\." for m in middle if m]
        if mid_initials:
            branches.add(rf"{re.escape(first)}\s+{'\\s*'.join(mid_initials)}\s*{re.escape(last)}")
            branches.add(
                rf"{re.escape(initial)}\.\s*{'\\s*'.join(mid_initials)}\s*{re.escape(last)}"
            )

    ordered_branches = sorted(branches, key=len, reverse=True)
    # Letter-only boundaries: PyMuPDF glues affiliation digits to names ("Mina Yu1").
    text_re = re.compile(
        rf"(?<![^\W\d_])(?:{'|'.join(ordered_branches)})(?![^\W\d_])", re.IGNORECASE
    )

    concat_variants: set[str] = {rf"{re.escape(first_clean)}[-_.]?{re.escape(last)}"}
    first_alnum = re.sub(r"[^\w]+", "", first_clean)
    last_alnum = re.sub(r"[^\w]+", "", last)
    if first_alnum and last_alnum:
        concat_variants.add(rf"{re.escape(first_alnum)}{re.escape(last_alnum)}")
    folded_first = _ascii_fold(first_clean)
    folded_last = _ascii_fold(last)
    if folded_first and folded_last:
        concat_variants.add(rf"{re.escape(folded_first)}[-_.]?{re.escape(folded_last)}")
        folded_first_alnum = re.sub(r"[^\w]+", "", folded_first)
        folded_last_alnum = re.sub(r"[^\w]+", "", folded_last)
        if folded_first_alnum and folded_last_alnum:
            concat_variants.add(rf"{re.escape(folded_first_alnum)}{re.escape(folded_last_alnum)}")
    # Family name first, as in many addresses and handles ("chenmei", "park_jisoo").
    for given, family in {(first_clean, last), (folded_first, folded_last)}:
        given_alnum = re.sub(r"[^\w]+", "", given)
        family_alnum = re.sub(r"[^\w]+", "", family)
        if given_alnum and family_alnum:
            concat_variants.add(rf"{re.escape(family_alnum)}[-_.]?{re.escape(given_alnum)}")
    if middle:
        mid_joined = "".join(re.sub(r"[^\w]+", "", m) for m in middle)
        if mid_joined:
            concat_variants.add(
                rf"{re.escape(first_clean)}[-_.]?{re.escape(mid_joined)}[-_.]?{re.escape(last)}"
            )
    ordered_concat = sorted(concat_variants, key=len, reverse=True)
    uri_concat_re = re.compile(
        rf"(?<![^\W\d_])(?:{'|'.join(ordered_concat)})(?![^\W\d_])",
        re.IGNORECASE,
    )

    last_forms = {last.casefold()}
    if len(folded_last) >= 2:
        last_forms.add(folded_last.casefold())

    return _AuthorPattern(
        raw=cleaned,
        last_forms=frozenset(last_forms),
        text_re=text_re,
        uri_concat_re=uri_concat_re,
    )


def _enclosing_parens(text: str, start: int, end: int) -> tuple[int, int] | None:
    depth = 0
    open_idx = -1
    for i in range(start - 1, -1, -1):
        ch = text[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                open_idx = i
                break
            depth -= 1
    if open_idx == -1:
        return None

    depth = 0
    close_idx = -1
    for i in range(end, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                close_idx = i
                break
            depth -= 1
    if close_idx == -1:
        return None
    return open_idx, close_idx


def _is_citation_context(text: str, start: int, end: int) -> bool:
    window = text[end : end + 50]
    et_al = _ET_AL_RE.search(window)
    if et_al is not None and et_al.start() <= 40:
        return True
    year = _YEAR_RE.search(window)
    if year is not None and year.start() <= 40:
        return True

    parens = _enclosing_parens(text, start, end)
    if parens is not None:
        open_idx, close_idx = parens
        if _YEAR_RE.search(text[open_idx : close_idx + 1]) is not None:
            return True
    return False


def _split_url(uri: str) -> SplitResult | None:
    """Split a URL, or return None when the extracted text is not parseable."""
    try:
        return urlsplit(uri if "://" in uri else f"https://{uri}")
    except ValueError:
        return None


def _uri_matches_author(uri: str, author: _AuthorPattern) -> bool:
    decoded = unquote(uri)
    if author.text_re.search(decoded) is not None:
        return True
    if author.uri_concat_re.search(decoded) is not None:
        return True

    parsed = _split_url(uri)
    if parsed is None:
        return False
    for segment in parsed.path.split("/"):
        if not segment:
            continue
        seg_decoded = unquote(segment)
        seg_cf = seg_decoded.casefold()
        if seg_cf in author.last_forms or seg_cf.lstrip("~") in author.last_forms:
            return True
    return False


def _extract_urls_with_spans(text: str) -> list[tuple[str, int, int]]:
    urls: list[tuple[str, int, int]] = []
    occupied: list[tuple[int, int]] = []
    for match in _SCHEME_URL_RE.finditer(text):
        cleaned = match.group(0).rstrip(_TRAILING_URL_PUNCT)
        if cleaned:
            end = match.start() + len(cleaned)
            urls.append((cleaned, match.start(), end))
            occupied.append((match.start(), end))
    for match in _BARE_PERSONAL_URL_RE.finditer(text):
        if any(start <= match.start() < end for start, end in occupied):
            continue
        cleaned = match.group(0).rstrip(_TRAILING_URL_PUNCT)
        if cleaned:
            end = match.start() + len(cleaned)
            urls.append((cleaned, match.start(), end))
    return urls


def _extract_urls(text: str) -> list[str]:
    return [url for url, _, _ in _extract_urls_with_spans(text)]


def _normalize_url_key(uri: str) -> str:
    parsed = _split_url(uri)
    if parsed is None:
        return uri
    host = (parsed.hostname or "").casefold().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{host}{path}{query}"


def _is_personal_host(uri: str) -> tuple[bool, str | None]:
    parsed = _split_url(uri)
    if parsed is None:
        return False, None
    host = (parsed.hostname or "").casefold().rstrip(".")
    if not host:
        return False, None
    if host in _EXEMPT_HOSTS or any(host.endswith(f".{e}") for e in _EXEMPT_HOSTS):
        return False, host
    for personal_host in _PERSONAL_HOSTS:
        if host == personal_host or host.endswith(f".{personal_host}"):
            # An account made for the review ("anonymous-acl", "anonymousdemo.github.io").
            account = host.removesuffix(personal_host) + "/".join(parsed.path.split("/")[:2])
            return "anonym" not in account.casefold(), host
    return False, host


def _snippet(text: str, start: int, end: int, radius: int = 40) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return text[lo:hi].strip()


def _page1_abstract_boundary(ms: ParsedManuscript) -> tuple[int | None, float | None]:
    p1_abstract = [
        sp for sp in ms.spans if sp.page == 1 and _is_abstract_section(sp.section_id, sp.section_title)
    ]
    if not p1_abstract:
        return None, None
    first = min(p1_abstract, key=lambda sp: sp.reading_order)
    return first.reading_order, first.bbox[1]


def _is_front_or_before_abstract(
    span: TextSpan,
    first_abstract_order: int | None,
    first_abstract_y0: float | None,
) -> bool:
    sid = span.section_id.strip().casefold()
    if sid == "front" or sid.startswith("front-"):
        return True
    if span.page == 1 and first_abstract_order is not None:
        if span.reading_order < first_abstract_order:
            return True
        if first_abstract_y0 is not None and span.bbox[3] <= first_abstract_y0:
            return True
    return False


def _nearest_touching_span(ms: ParsedManuscript, page: int, bbox: BBox) -> TextSpan | None:
    """The manuscript span that contains or touches ``bbox`` on ``page``, if any."""
    best: TextSpan | None = None
    best_dist = _TOUCH_PT
    for sp in ms.spans:
        if sp.page != page:
            continue
        dist = _bbox_distance(bbox, sp.bbox)
        if dist <= best_dist:
            best, best_dist = sp, dist
    return best


def _is_related_work(ms: ParsedManuscript, span: TextSpan) -> bool:
    """True when ``span`` sits in Related Work or one of its subsections."""
    if _RELATED_WORK_RE.search(span.section_title):
        return True
    titles = {sec.section_id: sec.title for sec in ms.sections}
    parts = span.section_id.split(".")
    return any(
        _RELATED_WORK_RE.search(titles.get(".".join(parts[:i]), "")) for i in range(1, len(parts))
    )


def _sentence_at(text: str, pos: int) -> str:
    start = 0
    for m in _SENTENCE_END_RE.finditer(text):
        if m.end() > pos:
            return text[start : m.start() + 1]
        start = m.end()
    return text[start:]


def _span_sentences_for(span: TextSpan, host: str) -> list[str]:
    """Sentences of ``span`` that mention ``host``; the whole span when none does."""
    folded = span.text.casefold()
    hits = [_sentence_at(span.text, m.start()) for m in re.finditer(re.escape(host), folded)]
    return hits or [span.text]


def _cue_precedes_url(cue_re: re.Pattern[str], text: str, host: str) -> bool:
    """True when ``cue_re`` matches ``text`` ending before the last mention of ``host``.

    A cue after the link ("Following Lee et al. (U), we share weights") describes the
    sentence's own action, not the linked resource. Text that does not show the URL (a
    clickable word) keeps any cue.
    """
    url_pos = text.casefold().rfind(host)
    if url_pos < 0:
        return cue_re.search(text) is not None
    if _SEE_URL_FOR_RE.search(text):
        return True
    return any(m.end() <= url_pos for m in cue_re.finditer(text))


def _presented_as_own(texts: list[str], page: int, in_related_work: bool, host: str) -> bool:
    if any(_cue_precedes_url(_OWN_WORK_STRONG_RE, t.strip(), host) for t in texts):
        return True
    if in_related_work:
        return False
    return page <= _FRONT_PAGES or any(_cue_precedes_url(_OWN_WORK_WEAK_RE, t, host) for t in texts)


def check_author_names(inp: CheckInput) -> list[Finding]:
    """Check whether any supplied author name leaks in the PDF text, metadata, or links."""
    non_empty_authors = [a.strip() for a in inp.authors if a.strip()]
    if not non_empty_authors:
        return [
            Finding(
                check_id="anon.author_name",
                severity=Severity.NOT_CHECKED,
                title="Author names not checked",
                detail=(
                    f"No author names were provided; {_NO_AUTHORS_HINT}."
                ),
                rule_url=_ANON_RULE,
            )
        ]

    patterns: list[_AuthorPattern] = []
    skipped: list[str] = []
    for author_entry in non_empty_authors:
        compiled = _compile_author(author_entry)
        if compiled is None:
            skipped.append(author_entry)
        else:
            patterns.append(compiled)

    skipped_list = ", ".join(repr(s) for s in skipped)
    if not patterns:
        return [
            Finding(
                check_id="anon.author_name",
                severity=Severity.NOT_CHECKED,
                title="Author names not checked",
                detail=(
                    f"No searchable author names were supplied (skipped: {skipped_list}); "
                    f"supply full names, e.g. 'Jane Doe'; a last name alone is never matched."
                ),
                rule_url=_ANON_RULE,
            )
        ]

    findings: list[Finding] = []
    first_abstract_order, first_abstract_y0 = _page1_abstract_boundary(inp.ms)

    # 1. PDF metadata fields: author, title, subject, keywords, creator -> BLOCKING.
    for key, value in inp.facts.metadata.items():
        if key.casefold() not in _AUTHOR_METADATA_FIELDS:
            continue
        for author in patterns:
            match = author.text_re.search(value)
            if match is not None:
                findings.append(
                    Finding(
                        check_id="anon.author_name",
                        severity=Severity.BLOCKING,
                        title=f"Author name in PDF metadata ({key})",
                        detail=(
                            f"Author name {author.raw!r} matched {match.group(0)!r} in PDF metadata "
                            f"field {key!r} ({value!r}). PDF metadata is document-level and has no "
                            f"page location."
                        ),
                        rule_url=_ANON_RULE,
                    )
                )

    # 2. Link URIs and URLs outside References -> CHECK; on page 1 above the abstract -> BLOCKING.
    #    A name inside a URL is a lead, not a certainty: usernames differ from names, and a
    #    co-author's name can belong to a third party hosting a dataset.
    seen_uri_hits: set[tuple[str, int, str]] = set()

    def _above_abstract(page: int, bbox: BBox) -> bool:
        if page != 1:
            return False
        if first_abstract_y0 is not None and bbox[3] <= first_abstract_y0:
            return True
        span = _nearest_touching_span(inp.ms, page, bbox)
        return span is not None and _is_front_or_before_abstract(
            span, first_abstract_order, first_abstract_y0
        )

    def _record_uri_hit(
        author: _AuthorPattern,
        uri: str,
        page: int,
        bbox: BBox,
        title: str,
        on_front: bool,
        kind: str = "link URI",
    ) -> None:
        url_key = uri.casefold() if kind == "email address" else _normalize_url_key(uri)
        hit_key = (author.raw.casefold(), page, url_key)
        if hit_key in seen_uri_hits:
            return
        seen_uri_hits.add(hit_key)
        severity = Severity.BLOCKING if on_front else Severity.CHECK
        where = (
            " before the abstract" if on_front else "; verify the link does not identify an author"
        )
        if kind == "email address":
            where = "" if on_front else "; verify it does not identify an author"
        findings.append(
            Finding(
                check_id="anon.author_name",
                severity=severity,
                title=title,
                detail=f"Author name {author.raw!r} appears in {kind} {uri!r} on page {page}{where}.",
                rule_url=_ANON_RULE,
                locations=[Location(page=page, bbox=bbox, quote=uri)],
            )
        )

    for link in inp.facts.links:
        if _is_in_references(inp.ms, link.page, link.bbox):
            continue
        for author in patterns:
            if _uri_matches_author(link.uri, author):
                _record_uri_hit(
                    author,
                    link.uri,
                    link.page,
                    link.bbox,
                    "Author name in link URI",
                    _above_abstract(link.page, link.bbox),
                )

    for run in inp.facts.runs:
        if _is_in_references(inp.ms, run.page, run.bbox):
            continue
        for url in _extract_urls(run.text):
            for author in patterns:
                if _uri_matches_author(url, author):
                    _record_uri_hit(
                        author,
                        url,
                        run.page,
                        run.bbox,
                        "Author name in URL",
                        _above_abstract(run.page, run.bbox),
                    )

    # 3. Manuscript spans (front/before-abstract, acknowledgements -> BLOCKING; body -> CHECK;
    #    references and body citation contexts -> ignored).
    for span in inp.ms.spans:
        if _is_references_section(span.section_id, span.section_title):
            continue

        in_front = _is_front_or_before_abstract(span, first_abstract_order, first_abstract_y0)
        in_ack = _is_acknowledgements_section(span.section_id, span.section_title)

        matched_url_ranges: list[tuple[int, int]] = []
        for url, u_start, u_end in _extract_urls_with_spans(span.text):
            url_matched = False
            for author in patterns:
                if _uri_matches_author(url, author):
                    url_matched = True
                    _record_uri_hit(
                        author, url, span.page, span.bbox, "Author name in URL", in_front
                    )
            if url_matched:
                matched_url_ranges.append((u_start, u_end))

        # An author's email address (often a "Corresponding author" footnote): on page 1 it
        # is contact information for the authors -> BLOCKING; later pages -> CHECK.
        for email in _EMAIL_RE.finditer(span.text):
            local = email.group(0).partition("@")[0]
            for author in patterns:
                if author.uri_concat_re.search(local):
                    _record_uri_hit(
                        author, email.group(0), span.page, span.bbox,
                        "Author email address", span.page == 1, kind="email address",
                    )

        for author in patterns:
            for match in author.text_re.finditer(span.text):
                if any(
                    u_start <= match.start() and match.end() <= u_end
                    for u_start, u_end in matched_url_ranges
                ):
                    continue
                if in_front:
                    findings.append(
                        Finding(
                            check_id="anon.author_name",
                            severity=Severity.BLOCKING,
                            title="Author name on front page",
                            detail=(
                                f"Author name {author.raw!r} matched {match.group(0)!r} "
                                f"on page {span.page} before the abstract."
                            ),
                            rule_url=_ANON_RULE,
                            locations=[
                                Location(
                                    page=span.page,
                                    bbox=span.bbox,
                                    quote=_snippet(span.text, match.start(), match.end()),
                                )
                            ],
                        )
                    )
                elif in_ack:
                    findings.append(
                        Finding(
                            check_id="anon.author_name",
                            severity=Severity.BLOCKING,
                            title="Author name in Acknowledgements",
                            detail=(
                                f"Author name {author.raw!r} matched {match.group(0)!r} "
                                f"in section {span.section_title!r} on page {span.page}."
                            ),
                            rule_url=_ANON_RULE,
                            locations=[
                                Location(
                                    page=span.page,
                                    bbox=span.bbox,
                                    quote=_snippet(span.text, match.start(), match.end()),
                                )
                            ],
                        )
                    )
                else:
                    if _is_citation_context(span.text, match.start(), match.end()):
                        continue
                    findings.append(
                        Finding(
                            check_id="anon.author_name",
                            severity=Severity.CHECK,
                            title="Author name in body text",
                            detail=(
                                f"Author name {author.raw!r} matched {match.group(0)!r} "
                                f"in section {span.section_title!r} on page {span.page} "
                                f"outside a citation context; verify anonymity."
                            ),
                            rule_url=_ANON_RULE,
                            locations=[
                                Location(
                                    page=span.page,
                                    bbox=span.bbox,
                                    quote=_snippet(span.text, match.start(), match.end()),
                                )
                            ],
                        )
                    )

    skipped_note = (
        f" Skipped author entry(s) without a full name: {skipped_list} "
        f"(supply full names, e.g. 'Jane Doe'; a last name alone is never matched)."
        if skipped
        else ""
    )

    if not findings:
        return [
            Finding(
                check_id="anon.author_name",
                severity=Severity.OK,
                title="No author name leaks found",
                detail=(
                    f"Searched for {len(patterns)} author name(s); no non-citation leaks detected."
                    f"{skipped_note}"
                ),
                rule_url=_ANON_RULE,
            )
        ]
    if skipped_note:
        findings = [
            f.model_copy(update={"detail": f"{f.detail}{skipped_note}"}) for f in findings
        ]
    return findings


def check_metadata(inp: CheckInput) -> list[Finding]:
    """Check whether the PDF metadata 'author' field is set to a non-anonymous value."""
    author_val = ""
    for key, value in inp.facts.metadata.items():
        if key.casefold() == "author":
            author_val = value.strip()
            break

    if not author_val or author_val.casefold() == "anonymous":
        return [
            Finding(
                check_id="anon.metadata_author",
                severity=Severity.OK,
                title="PDF metadata author is clean",
                detail=(
                    "PDF metadata 'author' is empty or set to 'anonymous'."
                ),
                rule_url=_ANON_RULE,
            )
        ]

    return [
        Finding(
            check_id="anon.metadata_author",
            severity=Severity.BLOCKING,
            title="PDF metadata contains author",
            detail=(
                f"PDF metadata 'author' is set to {author_val!r}; clear it or set it to "
                f"'anonymous' before submitting. PDF metadata is document-level and has no "
                f"page location."
            ),
            rule_url=_ANON_RULE,
        )
    ]


def check_links(inp: CheckInput) -> list[Finding]:
    """Check for links the paper presents as its own on personal or repository hosts.

    Links to third-party code, data and models (in Related Work, or in bare footnotes after the
    first pages) are not flagged; see ``_presented_as_own``.
    """
    findings: list[Finding] = []
    seen: set[tuple[int, str]] = set()

    def _record(
        uri: str,
        page: int,
        bbox: BBox,
        texts: list[str],
        span: TextSpan | None,
        *,
        read_span: bool = True,
    ) -> None:
        is_personal, host = _is_personal_host(uri)
        if not is_personal or host is None:
            return
        dedup_key = (page, _normalize_url_key(uri))
        if dedup_key in seen:
            return
        bare_host = host.removeprefix("www.")
        if span is not None and read_span:
            texts = texts + _span_sentences_for(span, bare_host)
        in_related_work = span is not None and _is_related_work(inp.ms, span)
        if not _presented_as_own(texts, page, in_related_work, bare_host):
            return
        seen.add(dedup_key)
        findings.append(
            Finding(
                check_id="anon.personal_link",
                severity=Severity.CHECK,
                title=f"Potentially deanonymizing link ({host})",
                detail=(
                    f"Link {uri!r} on page {page} points to {host}; verify it does not reveal "
                    f"author identity or replace it with an anonymous repository (e.g., "
                    f"anonymous.4open.science)."
                ),
                rule_url=_ANON_RULE,
                locations=[Location(page=page, bbox=bbox, quote=uri)],
            )
        )

    # 1. Clickable PDF link annotations outside References, read with the text they sit in.
    for link in inp.facts.links:
        if _is_in_references(inp.ms, link.page, link.bbox):
            continue
        texts = [
            run.text
            for run in inp.facts.runs
            if run.page == link.page and _bbox_distance(run.bbox, link.bbox) <= _TOUCH_PT
        ]
        span = _nearest_touching_span(inp.ms, link.page, link.bbox)
        _record(link.uri, link.page, link.bbox, texts, span)

    # 2. Plain-text URLs in raw PDF text runs outside References.
    for run in inp.facts.runs:
        if _is_in_references(inp.ms, run.page, run.bbox):
            continue
        urls = _extract_urls(run.text)
        if not urls:
            continue
        span = _nearest_touching_span(inp.ms, run.page, run.bbox)
        for url in urls:
            _record(url, run.page, run.bbox, [run.text], span)

    # 3. Plain-text URLs in parsed manuscript spans outside References.
    for span in inp.ms.spans:
        if _is_references_section(span.section_id, span.section_title):
            continue
        for url, start, _ in _extract_urls_with_spans(span.text):
            _record(
                url,
                span.page,
                span.bbox,
                [_sentence_at(span.text, start)],
                span,
                read_span=False,
            )

    if not findings:
        return [
            Finding(
                check_id="anon.personal_link",
                severity=Severity.OK,
                title="No personal links found outside References",
                detail="No links to personal hosting services were found outside References.",
                rule_url=_ANON_RULE,
            )
        ]
    return findings


def _is_ai_disclosure_sentence(sentence: str) -> bool:
    if _FUNDING_OR_GRANT_RE.search(sentence) is not None:
        return False
    if _AI_DIRECT_RE.search(sentence) is not None:
        return True
    return (
        _AI_ENTITY_RE.search(sentence) is not None
        and _WRITING_HELP_RE.search(sentence) is not None
    )


def _non_ai_sentences(text: str) -> list[str]:
    stripped = _ACK_HEADING_PREFIX_RE.sub("", text).strip()
    if not stripped:
        return []
    kept: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(stripped):
        candidate = sentence.strip()
        if not candidate:
            continue
        if _is_ai_disclosure_sentence(candidate):
            continue
        kept.append(candidate)
    return kept


def check_acknowledgements(inp: CheckInput) -> list[Finding]:
    """Check for a non-empty Acknowledgements section beyond AI writing-help disclosures."""
    findings: list[Finding] = []
    spans_by_sec: dict[str, list[TextSpan]] = {}
    for sp in inp.ms.spans:
        spans_by_sec.setdefault(sp.section_id, []).append(sp)

    for section in inp.ms.sections:
        if not _is_acknowledgements_section(section.section_id, section.title):
            continue
        sec_spans = spans_by_sec.get(section.section_id, [])
        remaining_sentences: list[str] = []
        locations: list[Location] = []
        for sp in sec_spans:
            kept = _non_ai_sentences(sp.text)
            if kept:
                remaining_sentences.extend(kept)
                locations.append(Location(page=sp.page, bbox=sp.bbox, quote=" ".join(kept)))
        if remaining_sentences:
            preview = " ".join(remaining_sentences)
            if len(preview) > 200:
                preview = preview[:197].rstrip() + "..."
            findings.append(
                Finding(
                    check_id="anon.acknowledgements",
                    severity=Severity.CHECK,
                    title="Acknowledgements section present",
                    detail=(
                        f"Section {section.title!r} contains text beyond AI writing-help "
                        f"disclosures ({preview!r}); remove identifying acknowledgements or "
                        f"funding statements before anonymous submission."
                    ),
                    rule_url=_ANON_RULE,
                    locations=locations,
                )
            )

    if not findings:
        return [
            Finding(
                check_id="anon.acknowledgements",
                severity=Severity.OK,
                title="No identifying Acknowledgements section found",
                detail="No non-AI-disclosure Acknowledgements section was found.",
                rule_url=_ANON_RULE,
            )
        ]
    return findings
