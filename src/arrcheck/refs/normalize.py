"""Text normalization for titles, names and identifier extraction."""

from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import dataclass
from importlib.resources import files

_GREEK_NAMES = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "omicron",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
]
# One table for both LaTeX commands (\alpha, \Gamma) and Unicode letters (α, Γ).
GREEK: dict[str, str] = {}
for _name in _GREEK_NAMES:
    _uname = "LAMDA" if _name == "lambda" else _name.upper()  # Unicode spelling
    GREEK[_name] = unicodedata.lookup(f"GREEK SMALL LETTER {_uname}")
    GREEK[_name.capitalize()] = unicodedata.lookup(f"GREEK CAPITAL LETTER {_uname}")
GREEK["varepsilon"] = "ϵ"
GREEK["vartheta"] = "ϑ"
GREEK["varphi"] = "ϕ"
GREEK["varsigma"] = "ς"
_GREEK_CHAR_TO_NAME = {char: name for name, char in GREEK.items()}
_GREEK_CHAR_TO_NAME["ς"] = "sigma"
_GREEK_CHAR_TO_NAME["ϵ"] = "epsilon"
_GREEK_CHAR_TO_NAME["ϑ"] = "theta"
_GREEK_CHAR_TO_NAME["ϕ"] = "phi"
_GREEK_CHAR_TO_NAME["∞"] = "infinity"  # "∞Bench" is cited as "Infinity bench"


def _symbol_name(ch: str) -> str:
    """A Greek letter or ∞ as its name; math-alphabet letters (𝜎) count as
    the plain letter."""
    if ch < "\u0370":
        return ch
    name = _GREEK_CHAR_TO_NAME.get(ch)
    if name is None:
        name = _GREEK_CHAR_TO_NAME.get(unicodedata.normalize("NFKC", ch), ch)
    return name


_ACCENTS = {
    "`": "\u0300",
    "'": "\u0301",
    "^": "\u0302",
    '"': "\u0308",
    "~": "\u0303",
    "=": "\u0304",
    ".": "\u0307",
    "u": "\u0306",
    "v": "\u030c",
    "H": "\u030b",
    "c": "\u0327",
    "d": "\u0323",
    "b": "\u0331",
    "k": "\u0328",
    "r": "\u030a",
}
_SYM = r"[`'^\"~=.]"
_LET = r"[uvHcdbkr]"
_ACC = rf"(?:{_SYM}|{_LET}(?![A-Za-z]))"
_LETTER = r"(\\[ij]|[A-Za-z])"
_ACCENT_RES = (
    re.compile(rf"\{{\\({_ACC})\s*\{{?{_LETTER}\}}?\}}"),  # {\"u} / {\"{u}}
    re.compile(rf"\\({_ACC})\s*\{{{_LETTER}\}}"),  # \"{u}
    re.compile(rf"\\({_SYM}){_LETTER}"),  # \"u
    re.compile(rf"\\({_LET})\s+{_LETTER}"),  # \v s
)
_TAG_RE = re.compile(r"<[^<>]+>")
_UNWRAP_RE = re.compile(
    r"\\(?:emph|textit|textbf|textsc|texttt|textrm|textsf|mathrm|mathit|mathbf|text)\s*\{"
)
_CMD_RE = re.compile(r"\\([A-Za-z]+)(\s*)")
# Letter commands for special characters, mapped to Unicode; fold handles the rest.
_LETTER_CMDS = {
    "L": "Ł",
    "l": "ł",
    "o": "ø",
    "O": "Ø",
    "ss": "ß",
    "i": "ı",
    "j": "ȷ",
    "aa": "å",
    "AA": "Å",
    "ae": "æ",
    "AE": "Æ",
    "oe": "œ",
    "OE": "Œ",
}
_WS_RE = re.compile(r"\s+")

_LETTER_MAP = {
    "ø": "o",
    "Ø": "O",
    "ł": "l",
    "Ł": "L",
    "ß": "ss",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "đ": "d",
    "Đ": "D",
    "ı": "i",
    "ȷ": "j",
    "þ": "th",
    "Þ": "Th",
}
_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_QUOTES = '\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u2032\u2033`"'
# pdfTeX spacing accents (U+00B4 etc.) decompose to space + mark under NFKD,
# splitting the word they sit in: dropped before NFKD.
_SPACING_ACCENTS = "\u00b4\u00a8\u02c6\u02c7\u02d8\u02d9\u02da\u02db\u02dc\u02dd\u00b8"
_FOLD_TABLE = str.maketrans(
    {
        **_LETTER_MAP,
        **dict.fromkeys(_DASHES, "-"),
        **dict.fromkeys(_QUOTES, "'"),
        **dict.fromkeys(_SPACING_ACCENTS, ""),
    }
)


def _compose(match: re.Match[str]) -> str:
    accent, letter = match.group(1), match.group(2)
    base = letter[1] if letter.startswith("\\") else letter
    return unicodedata.normalize("NFC", base + _ACCENTS[accent])


def _command(match: re.Match[str]) -> str:
    name, space = match.group(1), match.group(2)
    # Greek commands become the Unicode letter, so variants share the char->name map.
    # Word-producing commands keep the space after them; letter commands sit
    # inside a word, where TeX treats the space only as a terminator.
    if name in GREEK:
        return GREEK[name] + space
    if name == "infty":
        return "∞" + space
    if name == "LaTeX":
        return "latex" + space
    if name == "TeX":
        return "tex" + space
    return _LETTER_CMDS.get(name, "")


def strip_markup(text: str) -> str:
    """Remove HTML/XML and LaTeX markup; case is kept."""
    text = _TAG_RE.sub("", html.unescape(text))
    for regex in _ACCENT_RES:
        text = regex.sub(_compose, text)
    text = text.replace("\\&", "&").replace("\\%", "%").replace("\\_", "_")
    text = text.replace("---", "\u2014").replace("--", "\u2013").replace("~", " ")
    text = _UNWRAP_RE.sub("{", text)
    text = _CMD_RE.sub(_command, text)
    text = "".join(_symbol_name(ch) for ch in text)
    text = text.replace("$", "").replace("{", "").replace("}", "").replace("\\", "")
    return _WS_RE.sub(" ", text).strip()


def fold(text: str) -> str:
    """strip_markup, then Unicode folding (accents and look-alike characters) and casefold."""
    text = unicodedata.normalize("NFKD", strip_markup(text).translate(_FOLD_TABLE))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.translate(_FOLD_TABLE).casefold()


_PDF_HYPHEN_RE = re.compile(r"(\w)-\s+(\w)")
_PUNCT_RE = re.compile(r"[^\w]+|_")


def title_tokens(text: str, *, from_pdf: bool = False) -> list[str]:
    """Fold ``text`` and split it into words at punctuation; ``from_pdf`` rejoins line-wrap hyphens."""
    text = fold(text)
    if from_pdf:
        text = _WS_RE.sub(" ", _PDF_HYPHEN_RE.sub(r"\1\2", text))
    return _PUNCT_RE.sub(" ", text).split()


def compact(tokens: list[str]) -> str:
    """Tokens joined with no separator."""
    return "".join(tokens)


_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)
_DOI_TRAIL = ".,;:)]}'\""
_ARXIV_ID = r"(\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?"
_ARXIV_RE = re.compile(
    rf"(?:arxiv\s*[:.]\s*|arxiv\.org/(?:abs|pdf)/|(?:corr|arxiv)\s*,?\s*abs/){_ARXIV_ID}",
    re.IGNORECASE,
)


def extract_doi(*texts: str) -> str:
    """First DOI in the texts, lower-cased; arXiv DOIs (10.48550) yield ""."""
    for text in texts:
        for match in _DOI_RE.finditer(text):
            doi = match.group(0).rstrip(_DOI_TRAIL).lower()
            if not doi.startswith("10.48550/"):
                return doi
    return ""


def extract_arxiv_id(*texts: str) -> str:
    """First arXiv ID (new or old form) in the texts, version suffix dropped."""
    for text in texts:
        match = _ARXIV_RE.search(text)
        if match:
            return match.group(1)
    return ""


_PARTICLES = frozenset(
    {
        "van",
        "von",
        "der",
        "den",
        "de",
        "del",
        "della",
        "di",
        "da",
        "dos",
        "das",
        "du",
        "la",
        "le",
        "ter",
        "ten",
        "bin",
        "ibn",
        "al",
        "el",
        "st",
        "zu",
        "af",
    }
)
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
_DBLP_RE = re.compile(r"\s+\d{4}$")
_NAME_SPLIT_RE = re.compile(r"[\s.]+")
_NAME_CHARS_RE = re.compile(r"[^\w-]+")
_INITIALS_RE = re.compile(r"^[A-Z]{2,3}$")


@dataclass(frozen=True)
class Name:
    """A person name split into a folded family name and given-name tokens."""

    raw: str
    last: str
    given: tuple[str, ...]

    @property
    def initial(self) -> str:
        return self.given[0][0] if self.given else ""


def _name_tokens(text: str) -> list[str]:
    tokens = (_NAME_CHARS_RE.sub("", t).strip("-") for t in _NAME_SPLIT_RE.split(text))
    return [t for t in tokens if t and t not in _SUFFIXES]


def parse_name(raw: str) -> Name:
    """Parse "First Last", "Last, First" or "Last, Jr., First"."""
    parts = [
        p
        for p in (_name_tokens(p) for p in _DBLP_RE.sub("", fold(raw)).split(","))
        if p
    ]
    if not parts:
        return Name(raw, "", ())
    if len(parts) >= 2:
        return Name(raw, "".join(parts[0]), tuple(parts[-1]))
    tokens = parts[0]
    # Upper-case short tokens ("DE", "FO") are initials, unless the whole name
    # is in capitals ("JOHN DE SOUZA"): judged by the final token's case.
    raw_tokens = _name_tokens(strip_markup(raw))
    mixed = bool(raw_tokens) and any(ch.islower() for ch in raw_tokens[-1])
    initials = {t.casefold() for t in raw_tokens if mixed and _INITIALS_RE.match(t)}
    start = len(tokens) - 1
    while (
        start > 0 and tokens[start - 1] in _PARTICLES and tokens[start - 1] not in initials
    ):
        start -= 1
    if start == 0 and len(tokens) > 1:  # all-particle prefix: keep the first as given
        start = 1
    return Name(raw, "".join(tokens[start:]), tuple(tokens[:start]))


_VENUE_DATA = json.loads(
    files("arrcheck.refs").joinpath("venues.json").read_text(encoding="utf-8")
)["venues"]
_VENUES = [(e["canonical"], [re.compile(p) for p in e["patterns"]]) for e in _VENUE_DATA]
VENUE_MEMBERS: dict[str, frozenset[str]] = {
    e["canonical"]: frozenset(e["also"]) for e in _VENUE_DATA if "also" in e
}
"""Joint venues (e.g. LREC-COLING) and the member venues they also count as."""
_PREPRINT_RE = re.compile(r"preprint|biorxiv|ssrn")


def canonical_venue(venue: str) -> str | None:
    """Canonical short name from venues.json (first matching entry), or None."""
    folded = fold(venue)
    for canonical, patterns in _VENUES:
        if any(p.search(folded) for p in patterns):
            return canonical
    return None


def is_preprint(venue: str) -> bool:
    """arXiv/CoRR or a preprint server."""
    return canonical_venue(venue) == "arXiv" or bool(_PREPRINT_RE.search(fold(venue)))
