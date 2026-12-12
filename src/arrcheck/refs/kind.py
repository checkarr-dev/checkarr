"""Tell references to web pages, models and software from references to papers.

Scholarly databases do not list a model page, a GitHub repository or a blog
post, so a lookup that finds nothing for one says nothing about the citation.
The entry is judged as printed in the PDF: a bib entry's own raw text is
BibTeX, whose ``url`` fields point at papers too.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from arrcheck.refs.model import CitedRef

# The start of a printed URL; LaTeX may break it after "https:" or "//".
_URL_START_RE = re.compile(r"https?:\s*//\s*(?=\S)|(?<![\w./@])www\.(?=\S)", re.IGNORECASE)
_NEXT_TOKEN_RE = re.compile(r"\s+(\S+)")
# Characters that end a sentence or enclose a link, not part of it.
_TRAILING = ")>]}\"\u201d\u2019'.,;:"
_OPENING = {")": "(", "]": "[", "}": "{"}
# Tokens that never continue a link broken across a line: a date, a number,
# an access note, a capitalised word starting the next field, an acronym or
# venue ("ACL", "NeurIPS/ICML", "arXiv"), a bibliography abbreviation.
_NOT_CONTINUATION_RE = re.compile(
    r"^\(?(?:\d{4}(?:[-/.]\d{1,2}){0,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\)?[.,;:)]*$"
    r"|^\d+[.,;:)]*$"
    r"|^(?i:accessed|retrieved|last|visited|available|online)\b"
    r"|^(?i:et|al|pp?|vol|no|pdf)\.?[.,;:]?$"
    r"|^[A-Z][a-z]+[.,;:]?$"
    r"|^[A-Z][\w-]*[A-Z]|^[a-z]+[A-Z]"
    r"|^[^\w%~.-]"
)
# The rest of a domain broken after a dot: "com" after "https://suno.".
_TLD_RE = re.compile(r"^[a-z]{2,}(?:[/.?#]|$)")
# Next token that holds a path: "news/claude-opus-4-1" after "anthropic.com/".
_PATH_TOKEN_RE = re.compile(r"[\w./-]*/")
_BIB_TYPE_RE = re.compile(r"^\s*@\s*(\w+)")
# Entry types of papers: such an entry is looked up whatever it links to,
# unless its venue names a blog, repository or model hub.
_BIB_PAPER_TYPES = frozenset(
    {"article", "inproceedings", "conference", "incollection", "inbook", "book",
     "proceedings", "phdthesis", "mastersthesis", "thesis"}
)
_BIB_URL_RE = re.compile(r"(?:https?://|(?<![\w./@])www\.)[^\s{}\"]+", re.IGNORECASE)
_LATEX_ESCAPE_RE = re.compile(r"\\([_%#&~$])")
# Domains of papers: a link to one of these (or a subdomain) does not make the
# entry a web page. Only the link's host is compared, never its path.
_SCHOLARLY_DOMAINS = frozenset(
    {
        "aaai.org", "aclanthology.org", "aclweb.org", "acm.org", "archives-ouvertes.fr",
        "arxiv.org", "biorxiv.org", "cambridge.org", "ceur-ws.org", "cell.com",
        "dblp.org", "degruyter.com", "direct.mit.edu", "doi.org", "ecva.net",
        "elsevier.com", "eprint.iacr.org", "escholarship.org", "europepmc.org",
        "frontiersin.org", "hal.science", "iclr.cc", "icml.cc", "ieee.org",
        "ijcai.org", "isca-archive.org", "isca-speech.org", "jmlr.org", "jstor.org",
        "mdpi.com", "medrxiv.org", "mlr.press", "nature.com", "ncbi.nlm.nih.gov",
        "neurips.cc", "nips.cc", "openreview.net", "osf.io", "oup.com", "plos.org",
        "pnas.org", "researchgate.net", "sagepub.com", "science.org",
        "sciencedirect.com", "semanticscholar.org", "springer.com",
        "springeropen.com", "ssrn.com", "tandfonline.com", "thecvf.com",
        "usenix.org", "wiley.com", "zenodo.org",
    }
)
_DATE = r"(?:\d|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
# An access date as printed: "Accessed: 2024-05-01", "Accessed on March 3",
# "Retrieved from <site>", "Last visited June 2024"; never a title word alone.
_ACCESSED_RE = re.compile(
    rf"\b(?:accessed|last\s+visited)\s*:?\s*(?:on\s+)?{_DATE}"
    r"|\bretrieved\s*:?\s*(?:from|on)\b",
    re.IGNORECASE,
)
# Venues of papers: an entry published in one is looked up whatever it links to.
_PAPER_VENUE_RE = re.compile(
    r"^\W*(?:in|proceedings|journal|transactions)\b", re.IGNORECASE
)
_WEB_VENUE_RE = re.compile(
    r"\b(?:blog|notion|github|hugging\s*face|model card|web\s?page|website"
    r"|data consortium)\b",
    re.IGNORECASE,
)


def _host(url: str) -> str | None:
    """The link's host, or None for text that is not a usable link."""
    try:
        host = urlsplit(url if "://" in url else f"https://{url}").hostname
    except ValueError:  # e.g. an unbalanced "[" picked up from the PDF text
        return None
    return host.casefold() if host else None


def _scholarly(host: str) -> bool:
    parts = host.split(".")
    return any(".".join(parts[i:]) in _SCHOLARLY_DOMAINS for i in range(len(parts)))


def _strip(url: str) -> str:
    """``url`` without the punctuation after it; a closing bracket stays
    when the link opened it ("wiki/Foo_(bar)")."""
    while url and url[-1] in _TRAILING:
        opening = _OPENING.get(url[-1])
        if opening is not None and url.count(url[-1]) <= url.count(opening):
            break
        url = url[:-1]
    return url


_COMMON_TLD_RE = re.compile(r"^(?:com|org|net|io|ai|co|dev|app|edu|gov)(?:[/?#]|\.?$)")


def _broken_host(url: str) -> bool:
    """Whether ``url`` is a host cut after a dot, before any path
    ("https://suno.", "https://assets.anthropic.")."""
    rest = url.split("://", 1)[-1]
    return rest.endswith(".") and "/" not in rest


def _one_label(url: str) -> bool:
    rest = url.split("://", 1)[-1]
    return "." not in rest[:-1].casefold().removeprefix("www.")


def _continues(url: str, token: str) -> bool:
    """Whether ``token`` is the rest of ``url``, broken across a line: the
    domain after a host cut at its dot, or after a "/", "-" or "_", or
    holding a path itself. Never after sentence punctuation."""
    if _broken_host(url):
        # A one-label host must go on; a longer one only with a common
        # top-level domain, so a sentence's next word is not taken.
        return bool((_TLD_RE if _one_label(url) else _COMMON_TLD_RE).match(token))
    if url[-1] in ".,;" or _NOT_CONTINUATION_RE.match(token):
        return False
    return url[-1] in "/-_" or bool(_PATH_TOKEN_RE.match(token))


def _printed_links(text: str) -> list[tuple[str, str | None]]:
    """Links as printed, rejoined where LaTeX broke them with a space, each
    with the other reading of its last break: without the last token joined,
    or with the next token joined when nothing was. None when there is none."""
    links: list[tuple[str, str | None]] = []
    end = 0
    for match in _URL_START_RE.finditer(text):
        if match.start() < end:
            continue
        first = _NEXT_TOKEN_RE.match(" " + text[match.end() :])
        if first is None:
            continue
        url = "".join(match.group(0).split()) + first.group(1)
        end = match.end() + len(first.group(1))
        before = None
        while (nxt := _NEXT_TOKEN_RE.match(text, end)) and _continues(url, nxt.group(1)):
            before = url
            url += nxt.group(1)
            end = nxt.end()
        if before is not None:
            alt = None if _broken_host(before) else _strip(before)
        elif (nxt := _NEXT_TOKEN_RE.match(text, end)) and url[-1] in "/-_" and nxt.group(1)[0].isalnum():
            alt = _strip(url + nxt.group(1))
        else:
            alt = None
        links.append((_strip(url), alt))
    return links


def _printed_urls(text: str) -> list[str]:
    """Links as printed, rejoined where LaTeX broke them with a space."""
    return [url for url, _ in _printed_links(text)]


def _bib_fields(ref: CitedRef, *names: str) -> list[str]:
    """The values of a bib entry's fields ``names`` that it has (macros resolved)."""
    return [ref.fields[n] for n in names if n in ref.fields]


def _bib_urls(ref: CitedRef) -> list[str]:
    """Links in a bib entry's url and howpublished fields ("www." ones get https://)."""
    return [
        _strip(url.group(0) if url.group(0)[:4].lower() == "http" else f"https://{url.group(0)}")
        for field in _bib_fields(ref, "url", "howpublished")
        for url in _BIB_URL_RE.finditer(_LATEX_ESCAPE_RE.sub(r"\1", field))
    ]


def _bib_may_cite_web(ref: CitedRef) -> bool:
    """Whether an unpaired bib entry may cite a web page: a venue naming one,
    or neither a paper's entry type nor a ``booktitle`` or ``journal``.
    BibTeX venues do not start with "Proceedings" as printed ones do
    ("Findings of the ACL"), so the entry type and fields decide."""
    if _WEB_VENUE_RE.search(ref.venue):
        return True
    kind = _BIB_TYPE_RE.match(ref.raw)
    if kind and kind.group(1).lower() in _BIB_PAPER_TYPES:
        return False
    return not any(v.strip() for v in _bib_fields(ref, "booktitle", "journal"))


def _bib_access_date(ref: CitedRef) -> bool:
    """Whether a bib entry gives an access date: a ``urldate`` field, or
    "Accessed ..." in ``note`` or ``howpublished`` (never in a title or abstract)."""
    if any(re.match(r"\s*\d", v) for v in _bib_fields(ref, "urldate")):
        return True
    return any(_ACCESSED_RE.search(v) for v in _bib_fields(ref, "note", "howpublished"))


def _web(urls: list[str]) -> list[str]:
    return [u for u in urls if (host := _host(u)) is not None and not _scholarly(host)]


def _printed(ref: CitedRef) -> str:
    """The entry as printed in the PDF: a PDF entry's text, or the text of the
    PDF entry a bib entry was paired with (its own text is BibTeX)."""
    return ref.raw if ref.origin == "pdf" else ref.pdf_raw


def cited_links(ref: CitedRef) -> list[str]:
    """The link a web-page entry cites, then the other reading of a printed
    link LaTeX broke with a space (see `cited_link`); empty without one."""
    if ref.origin == "bib" and (urls := _web(_bib_urls(ref))):
        return urls[:1]
    for url, alt in _printed_links(_printed(ref)):
        if _web([url]):
            return [url, alt] if alt is not None and alt != url and _web([alt]) else [url]
    return []


def cited_link(ref: CitedRef) -> str | None:
    """The first link to a host that does not publish papers: from a bib
    entry's url or howpublished field (unbroken by the PDF layout) when it
    has one, else as printed."""
    urls = cited_links(ref)
    return urls[0] if urls else None


def non_paper_reason(ref: CitedRef) -> str | None:
    """Why the entry cites a web page, model or software, or None.

    Judged on the entry as printed in the PDF; a bib entry that was not paired
    with a PDF entry (a .bib checked without a PDF) on its own fields, and only
    when its type and venue allow a web page (`_bib_may_cite_web`): the link in
    ``url`` or ``howpublished``, an access date (``urldate``, or "Accessed" in
    ``note`` or ``howpublished``; ignored next to a link to a paper host), and
    its venue. Signals: a link to a host that does not
    publish papers, an access date, or a venue naming a blog, repository or
    model hub. Only organisations as authors and no venue is not enough on
    its own ("OpenAI. 2023. <made-up title>." is how invented company reports
    look); with a link or access date the rules above already apply. An
    entry with a DOI or arXiv ID, or with a venue starting with "In",
    "Proceedings", "Journal" or "Transactions", is a paper: made-up entries
    must not escape the lookup by adding a link.
    """
    if ref.doi or ref.arxiv_id or _PAPER_VENUE_RE.match(ref.venue):
        return None
    if printed := _printed(ref):
        if _web(_printed_urls(printed)):
            return f"links to {cited_link(ref)}"
        if _ACCESSED_RE.search(printed):
            return "gives an access date"
    elif ref.origin == "bib":
        if not _bib_may_cite_web(ref):
            return None
        urls = _bib_urls(ref)
        if web := _web(urls):
            return f"links to {web[0]}"
        # Zotero adds urldate to every entry with a url, papers' too.
        scholarly = any((host := _host(u)) is not None and _scholarly(host) for u in urls)
        if not scholarly and _bib_access_date(ref):
            return "gives an access date"
    else:
        return None
    if match := _WEB_VENUE_RE.search(ref.venue):
        return f"published on a {match.group(0).lower()}"
    return None
