"""Local comparison of cited fields against source records."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from difflib import SequenceMatcher

from rapidfuzz.distance import OSA, Levenshtein

from arrcheck.refs.model import (
    DiffItem,
    DiffKind,
    DiffStatus,
    FieldDiff,
    SourceRecord,
    TitleLevel,
)
from arrcheck.refs.normalize import (
    _PARTICLES,
    VENUE_MEMBERS,
    Name,
    canonical_venue,
    compact,
    fold,
    is_preprint,
    parse_name,
    strip_markup,
    title_tokens,
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "on",
        "in",
        "to",
        "and",
        "with",
        "from",
        "by",
        "via",
        "at",
        "as",
    }
)

_MAIN_SPLIT_RE = re.compile(r":|\?| - | \u2013 |\u2014")
_LEVEL_STATUS = {
    TitleLevel.L0: DiffStatus.match,
    TitleLevel.L1: DiffStatus.match,
    TitleLevel.L2: DiffStatus.minor,
    TitleLevel.L3: DiffStatus.minor,
    TitleLevel.L4: DiffStatus.minor,
    TitleLevel.L5: DiffStatus.major,
}


def _same_word(a: str, b: str) -> bool:
    """Equal, or singular/plural forms of each other (longer word over 3 letters)."""
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    if len(long) <= 3:
        return False
    return long in (short + "s", short + "es") or (
        short.endswith("y") and long == short[:-1] + "ies"
    )


def word_forms(word: str) -> set[str]:
    """``word`` and its singular and plural forms, as `_same_word` pairs them."""
    candidates = {word, word + "s", word + "es", word[:-1], word[:-2]}
    if word.endswith("y"):
        candidates.add(word[:-1] + "ies")
    if word.endswith("ies"):
        candidates.add(word[:-3] + "y")
    return {c for c in candidates if c and _same_word(word, c)}


def _content(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS]


def _same_content(cited: list[str], found: list[str]) -> bool:
    c, f = _content(cited), _content(found)
    return len(c) == len(f) and all(_same_word(a, b) for a, b in zip(c, f, strict=True))


def _main_title(title: str, *, from_pdf: bool) -> list[str]:
    return title_tokens(
        _MAIN_SPLIT_RE.split(strip_markup(title), maxsplit=1)[0], from_pdf=from_pdf
    )


# A subtitle cited alone stands for the work only when it is this long.
_MIN_SUBTITLE_WORDS = 4


def _subtitle(title: str) -> list[str]:
    parts = _MAIN_SPLIT_RE.split(strip_markup(title), maxsplit=1)
    return title_tokens(parts[1]) if len(parts) == 2 else []


# Trailing words naming the kind of document, often left out of a citation.
_GENERIC_SUFFIXES = (
    ("technical", "report"),
    ("tech", "report"),
    ("system", "card"),
    ("model", "card"),
)


def _generic_suffix(longer: list[str], shorter: list[str]) -> str:
    """The generic suffix that ``longer`` adds to ``shorter``, or ""."""
    for suffix in _GENERIC_SUFFIXES:
        n = len(suffix)
        if (
            len(longer) > n
            and tuple(longer[-n:]) == suffix
            and compact(longer[:-n]) == compact(shorter)
        ):
            return " ".join(suffix)
    return ""


def _quoted(words: list[str]) -> str:
    return ", ".join(f"'{w}'" for w in words)


def _l2_note(cited: list[str], found: list[str]) -> str:
    """Name the stopwords and plural forms that differ."""
    only_cited = [w for w in cited if w not in found]
    only_found = [w for w in found if w not in cited]
    parts = []
    if only_cited:
        parts.append(f"cited has {_quoted(only_cited)}")
    if only_found:
        parts.append(f"record has {_quoted(only_found)}")
    return "; ".join(parts)


def _spelling_items(cited: list[str], found: list[str]) -> list[DiffItem] | None:
    """One spelling item per changed word, or None if the change is not L4."""
    if len(cited) != len(found):
        return None
    items: list[DiffItem] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        a=cited, b=found, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace" or i2 - i1 != j2 - j1:
            return None
        for offset, (c, f) in enumerate(zip(cited[i1:i2], found[j1:j2], strict=True)):
            if len(c) <= 4 or len(f) <= 4 or Levenshtein.distance(c, f) != 1:
                return None
            items.append(
                DiffItem(
                    kind=DiffKind.spelling, position=i1 + offset + 1, cited=c, found=f
                )
            )
    return items


def _level(
    cited: str, found: str, cited_from_pdf: bool
) -> tuple[TitleLevel, str, list[DiffItem]]:
    c_tokens = title_tokens(cited, from_pdf=cited_from_pdf)
    f_tokens = title_tokens(found)
    if c_tokens == f_tokens:
        return TitleLevel.L0, "", []
    if compact(c_tokens) == compact(f_tokens):
        return TitleLevel.L1, "", []
    if _same_content(c_tokens, f_tokens):
        return TitleLevel.L2, _l2_note(c_tokens, f_tokens), []
    c_main = _main_title(cited, from_pdf=cited_from_pdf)
    f_main = _main_title(found, from_pdf=False)
    c_compact, f_compact = compact(c_tokens), compact(f_tokens)
    if compact(c_main) != c_compact and compact(c_main) == f_compact:
        return TitleLevel.L3, "subtitle omitted", []
    if compact(f_main) != f_compact and compact(f_main) == c_compact:
        return TitleLevel.L3, "subtitle added", []
    f_sub = _subtitle(found)
    if len(_content(f_sub)) >= _MIN_SUBTITLE_WORDS and compact(f_sub) == c_compact:
        return TitleLevel.L3, "main title added", []
    if suffix := _generic_suffix(f_tokens, c_tokens):
        return TitleLevel.L3, f"'{suffix}' added", []
    if suffix := _generic_suffix(c_tokens, f_tokens):
        return TitleLevel.L3, f"'{suffix}' omitted", []
    spelling = _spelling_items(c_tokens, f_tokens)
    if spelling:
        note = "; ".join(f"cited '{i.cited}', record '{i.found}'" for i in spelling)
        return TitleLevel.L4, note, spelling
    c_content = [t for t in c_tokens if t not in STOPWORDS]
    f_content = [t for t in f_tokens if t not in STOPWORDS]
    removed = [t for t in c_content if t not in f_content]
    added = [t for t in f_content if t not in c_content]
    items = [
        DiffItem(kind=DiffKind.word_removed, position=c_tokens.index(w) + 1, cited=w)
        for w in removed
    ] + [DiffItem(kind=DiffKind.word_added, found=w) for w in added]
    note = _l2_note(removed, added) if items else "word order differs"
    return TitleLevel.L5, note, items


def compare_title(
    cited: str, found: str, *, cited_from_pdf: bool = False
) -> tuple[TitleLevel, FieldDiff]:
    """Classify a cited title against a record title; the first level that applies wins."""
    level, note, items = _level(cited, found, cited_from_pdf)
    diff = FieldDiff(
        field="title",
        status=_LEVEL_STATUS[level],
        cited=cited,
        found=found,
        note=note,
        items=items,
    )
    return level, diff


def _families(n: Name) -> dict[str, tuple[str, ...]]:
    """Each tail of the name's tokens (hyphens ignored) mapped to the tokens before it."""
    tokens = [*n.given, n.last]
    out = {
        "".join(tokens[k:]).replace("-", ""): tuple(tokens[:k])
        for k in range(1, len(tokens))
    }
    out[n.last.replace("-", "")] = n.given
    return out


def _initials_agree(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Either side's first initial is among the other's given-name initials."""
    return (
        not a
        or not b
        or a[0][0] in {t[0] for t in b}
        or b[0][0] in {t[0] for t in a}
    )


def _exact(a: Name, b: Name, *, strict: bool = False) -> bool:
    """Same family name on any tail of the tokens, with agreeing initials.

    Tails cover multi-word surnames and organisations glued onto the first
    name ("OpenAI Aaron Jaech"); initials cover names cited by a middle name.
    ``strict`` instead needs the same first given-name token.
    """
    fb = _families(b)
    return any(
        family in fb
        and (ga[:1] == fb[family][:1] if strict else _initials_agree(ga, fb[family]))
        for family, ga in _families(a).items()
    )


def _tokens(n: Name) -> list[str]:
    """Given-name tokens, then the family name split into its words and
    hyphen parts (recovered from the raw name; particles kept)."""
    words = [w for w in re.split(r"[^\w]+", fold(strip_markup(n.raw))) if w]
    last = n.last.replace("-", "")
    for k in range(1, len(words) + 1):
        for s in range(len(words) - k + 1):
            if "".join(words[s : s + k]) == last:
                return [*n.given, *words[s : s + k]]
    return [*n.given, *n.last.split("-")]


def _part_tails(n: Name) -> list[tuple[list[str], tuple[str, ...]]]:
    """Each tail of the tokens after the first, without particles, with the
    tokens before it."""
    tokens = _tokens(n)
    out = []
    for k in range(1, len(tokens)):
        tail = [t for t in tokens[k:] if t not in _PARTICLES]
        if tail:
            out.append((tail, tuple(tokens[:k])))
    return out


def _partial(a: Name, b: Name) -> bool:
    """One surname is a leading or trailing run of words of the other's
    ("Pedro Cuenca" in "Pedro Manuel Cuenca Jiménez", "Keivan Alizadeh" in
    "Keivan Alizadeh-Vahid"), with agreeing initials."""
    tails_b = _part_tails(b)
    for ta, ga in _part_tails(a):
        for tb, gb in tails_b:
            short, long_ = sorted((ta, tb), key=len)
            n = len(short)
            if (long_[:n] == short or long_[-n:] == short) and _initials_agree(ga, gb):
                return True
    return False


def _given_matches(given: str, last: str) -> bool:
    """A given-name token equals a family name, or is its initial."""
    return given == last or (len(given) == 1 and last.startswith(given))


def _swapped(a: Name, b: Name) -> bool:
    """Given and family names in the other order, also with initials
    ("Haihong E" / "E. Haihong" / "H. E")."""
    return (
        bool(a.given and b.given)
        and _given_matches(b.given[-1], a.last)
        and _given_matches(a.given[-1], b.last)
        and (b.given[-1] == a.last or a.given[-1] == b.last)
    )


def _misspelled(a: Name, b: Name) -> bool:
    """Same initial and family names one edit apart; swapping two adjacent
    letters is one edit ("Heylar" / "Helyar")."""
    return (
        len(a.last) >= 5
        and len(b.last) >= 5
        and bool(a.initial)
        and a.initial == b.initial
        and OSA.distance(a.last, b.last) == 1
    )


def _same_person(c: Name, f: Name, creators: list[list[Name]]) -> bool:
    """Both names are forms of one DBLP creator ("Zhitao Ying" and "R. Ying"
    through "Rex Ying"): each matches one of the creator's names exactly."""
    return any(
        any(_exact(c, x) for x in forms) and any(_exact(f, x) for x in forms)
        for forms in creators
    )


def _pair(
    cited: list[str], found: list[str], name_forms: Sequence[Sequence[str]] = ()
) -> tuple[dict[int, int], dict[int, int], set[int], set[int]]:
    """Greedy pairing: exact pass (identical first given names, then agreeing
    initials, then part of a multi-part surname, then forms of one DBLP
    creator in ``name_forms``), then spelling pass; returns exact, spelling,
    swapped, and the exact pairs made through DBLP name forms."""
    c_names = [parse_name(n) for n in cited]
    f_names = [parse_name(n) for n in found]
    creators = [[parse_name(n) for n in forms] for forms in name_forms]
    used: set[int] = set()
    exact: dict[int, int] = {}
    spelling: dict[int, int] = {}
    swapped: set[int] = set()
    aliased: set[int] = set()

    def same_person(c: Name, f: Name) -> bool:
        return _same_person(c, f, creators)

    passes = (
        lambda c, f: _exact(c, f, strict=True),
        lambda c, f: _exact(c, f),
        _partial,
        *((same_person,) if creators else ()),
    )
    for same in passes:
        for i, c in enumerate(c_names):
            if i in exact:
                continue
            j = next(
                (j for j, f in enumerate(f_names) if j not in used and same(c, f)),
                None,
            )
            if j is not None:
                exact[i] = j
                used.add(j)
                if same is same_person:
                    aliased.add(i)
    for i, c in enumerate(c_names):
        if i in exact:
            continue
        for j, f in enumerate(f_names):
            if j in used:
                continue
            if _misspelled(c, f) or _swapped(c, f):
                spelling[i] = j
                used.add(j)
                if not _misspelled(c, f):
                    swapped.add(i)
                break
    return exact, spelling, swapped, aliased


def author_overlap(cited: list[str], found: list[str]) -> float:
    """Share of cited names matched in the record (exact or spelling)."""
    if not cited:
        return 0.0
    exact, spelling, _, _ = _pair(cited, found)
    return (len(exact) + len(spelling)) / len(cited)


_NOTE_NAMES = 5


_GROUP_WORDS_RE = re.compile(
    r"team|group|consortium|collaboration|project|lab|institute|initiative",
    re.IGNORECASE,
)


# Group words of organisation authors ("Gemma Team", "BIG-bench authors").
_GROUP_TERMS_RE = re.compile(
    r"\b(?:team|group|consortium|authors|collaboration|labs?)\b", re.IGNORECASE
)
# Institutions, which Crossref lists as record authors ("Universidad del
# Quindío"); a citation naming one instead of people is not a group author.
_INSTITUTION_RE = re.compile(
    r"\b(?:universit(?:y|ies|é|à|ät|at|ade|ad)|universidad|institut[eo]?|college"
    r"|academy|laborator(?:y|ies)|department|faculty|foundation)\b",
    re.IGNORECASE,
)


def is_organisation_author(name: str, *, record: bool = False) -> bool:
    """An organisation author: one token, CamelCase ("OpenAI") or a group word,
    or several tokens with a whole group term ("Gemma Team", "BIG-bench authors",
    "Black Forest Labs") or ending in "AI" ("Inclusion AI"; not "Jun Ai").
    Institution names ("Stanford University") count only as ``record`` authors."""
    text = strip_markup(name)
    tokens = text.split()
    if len(tokens) > 1:
        # "AI" in capitals after a word not in capitals: "JUN AI" is a person.
        ends_ai = tokens[-1] == "AI" and not tokens[-2].isupper()
        return (
            ends_ai
            or bool(_GROUP_TERMS_RE.search(text))
            or (record and bool(_INSTITUTION_RE.search(text)))
        )
    if not tokens or len(tokens[0]) < 2:
        return False
    token = tokens[0]
    return any(ch.isupper() for ch in token[1:]) or bool(_GROUP_WORDS_RE.search(token))


def _name_words(name: str) -> list[str]:
    return [w for w in re.split(r"[^\w]+", fold(name)) if w]


def _glued_group(name: str, matched_found: list[list[str]]) -> bool:
    """The record glues this cited name onto a matched author's name
    ("Qwen" and "Qwen An Yang"): a group author the record does not list
    on its own."""
    words = _name_words(name)
    n = len(words)
    return n > 0 and any(len(f) > n and f[:n] == words for f in matched_found)


def _note_names(notes: list[str], label: str, names: list[str]) -> None:
    """Append one note naming the first few problem names of a kind."""
    if not names:
        return
    note = f"{label}: {', '.join(names[:_NOTE_NAMES])}"
    if len(names) > _NOTE_NAMES:
        note += f" and {len(names) - _NOTE_NAMES} more"
    notes.append(note)


def compare_authors(
    cited: list[str],
    truncated: bool,
    truncated_count: int | None,
    found: list[str],
    *,
    name_forms: Sequence[Sequence[str]] = (),
) -> FieldDiff:
    """Compare cited author names against a record's author list, name by name.

    ``name_forms`` lists, per DBLP creator of the work, all names DBLP knows
    for that person. A cited name and an unmatched record name that are both
    forms of one creator match (with a note), as the same person cited under
    another name.
    """
    joined_c, joined_f = "; ".join(cited), "; ".join(found)
    if not cited or not found:
        note = "no authors in citation" if not cited else "record lists no authors"
        return FieldDiff(
            field="authors",
            status=DiffStatus.unchecked,
            cited=joined_c,
            found=joined_f,
            note=note,
        )
    exact, spelling, swapped, aliased = _pair(cited, found, name_forms)
    items: list[DiffItem] = []
    notes: list[str] = []
    major = False
    for i, j in sorted(spelling.items()):
        items.append(
            DiffItem(
                kind=DiffKind.spelling, position=i + 1, cited=cited[i], found=found[j]
            )
        )
        why = "given/family order" if i in swapped else "spelling"
        notes.append(f"author {i + 1}: cited '{cited[i]}', record '{found[j]}' ({why})")
    for i in sorted(aliased):
        notes.append(
            f"author {i + 1}: cited '{cited[i]}', record '{found[exact[i]]}'"
            " (same person in DBLP)"
        )
    matched = {**exact, **spelling}
    used = set(matched.values())
    last_matched = max(used, default=-1)
    groups_only = all(is_organisation_author(n) for n in cited) and not all(
        is_organisation_author(n, record=True) for n in found
    )
    # The record names only the group ("DeepSeek-AI"); the citation lists members.
    record_groups_only = all(
        is_organisation_author(n, record=True) for n in found
    ) and not all(is_organisation_author(n) for n in cited)
    not_in_record: list[str] = []
    group_cited: list[str] = []
    matched_found = (
        [_name_words(found[j]) for j in used] if len(matched) < len(cited) else []
    )
    for i, name in enumerate(cited):
        if i in matched:
            continue
        items.append(DiffItem(kind=DiffKind.not_in_record, position=i + 1, cited=name))
        if groups_only or record_groups_only:
            continue
        if is_organisation_author(name) or _glued_group(name, matched_found):
            group_cited.append(f"{i + 1} '{name}'")
        else:
            major = True
            not_in_record.append(f"{i + 1} '{name}'")
    missing = [j for j in range(len(found)) if j not in used]
    not_cited: list[str] = []
    group_found: list[str] = []
    covered: list[int] = []
    # A truncated citation covers the record authors after its last listed
    # one, and also those it skips between listed ones when every cited
    # person is in the record; one before them stays major.
    cover_after = min(used, default=-1) if not not_in_record else last_matched
    trailing = sum(1 for j in missing if j > cover_after)
    if groups_only and missing:
        items.append(
            DiffItem(
                kind=DiffKind.missing_from_citation,
                found="; ".join(found[j] for j in missing),
            )
        )
        notes.append(f"cited as group author; record lists {len(missing)} authors")
        missing = []
    if record_groups_only and any(i not in matched for i in range(len(cited))):
        notes.append("record lists only the group author")
    for j in missing:
        if is_organisation_author(found[j], record=True):
            group_found.append(f"{j + 1} '{found[j]}'")
        elif truncated and j > cover_after:
            covered.append(j)
            continue
        else:
            major = True
            not_cited.append(f"{j + 1} '{found[j]}'")
        items.append(
            DiffItem(kind=DiffKind.missing_from_citation, position=j + 1, found=found[j])
        )
    _note_names(notes, "cited authors not in record", not_in_record)
    _note_names(notes, "cited group authors not in record", group_cited)
    _note_names(notes, "record authors not cited", not_cited)
    _note_names(notes, "record group authors not cited", group_found)
    if covered:
        items.append(
            DiffItem(kind=DiffKind.truncated, found="; ".join(found[j] for j in covered))
        )
        notes.append(f"citation truncated; {len(covered)} record authors not listed")
    if truncated and truncated_count is not None and truncated_count != trailing:
        items.append(DiffItem(kind=DiffKind.missing_from_citation))
        notes.append(
            f"citation says {truncated_count} more authors, record has {trailing} more"
        )
    order = [matched[i] for i in sorted(matched)]
    if any(b < a for a, b in itertools.pairwise(order)):
        items.append(DiffItem(kind=DiffKind.order))
        notes.append("author order differs")
    status = (
        DiffStatus.major if major else DiffStatus.minor if items else DiffStatus.match
    )
    return FieldDiff(
        field="authors",
        status=status,
        cited=joined_c,
        found=joined_f,
        note="; ".join(notes),
        items=items,
    )


_MIN_VENUE_RUN = 3


def _venue_words(venue: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(venue).replace("&", " and "))


def _contains_run(longer: list[str], shorter: list[str]) -> bool:
    n = len(shorter)
    return any(longer[i : i + n] == shorter for i in range(len(longer) - n + 1))


def _same_unknown_venue(a: str, b: str) -> bool:
    """Equal words, or the shorter venue (at least 3 words) is a contiguous run of the longer."""
    wa, wb = _venue_words(a), _venue_words(b)
    if wa == wb:
        return bool(wa)
    shorter, longer = sorted((wa, wb), key=len)
    return len(shorter) >= _MIN_VENUE_RUN and _contains_run(longer, shorter)


def _same_venue(a: str, b: str) -> bool:
    """Same canonical venue, or both unknown to the table and matching by words."""
    ca, cb = canonical_venue(a), canonical_venue(b)
    if ca is None and cb is None:
        return _same_unknown_venue(a, b)
    return ca == cb or (
        ca is not None
        and cb is not None
        and (ca in VENUE_MEMBERS.get(cb, ()) or cb in VENUE_MEMBERS.get(ca, ()))
    )


def _venue_label(venue: str) -> str:
    return canonical_venue(venue) or venue


def compare_venue(cited: str, versions: list[SourceRecord]) -> FieldDiff:
    """Compare a cited venue against the venues of all versions of the work."""
    venues = [v.venue for v in versions if v.venue]
    found = "; ".join(venues)

    def diff(status: DiffStatus, note: str = "") -> FieldDiff:
        return FieldDiff(
            field="venue", status=status, cited=cited, found=found, note=note
        )

    if not cited.strip():
        return diff(DiffStatus.unchecked, "no venue in citation")
    if not venues:
        return diff(DiffStatus.minor, "no record lists a venue")
    published = [v for v in venues if not is_preprint(v)]
    if is_preprint(cited) and published:
        return diff(
            DiffStatus.minor,
            f"cited as preprint; also published at {_venue_label(published[0])}",
        )
    if any(_same_venue(cited, v) for v in venues):
        return diff(DiffStatus.match)
    cited_canon = canonical_venue(cited)
    known = [c for c in (canonical_venue(v) for v in published) if c is not None]
    confirmed = [
        v
        for v in versions
        if v.source != "semantic_scholar"
        and v.venue
        and not is_preprint(v.venue)
        and canonical_venue(v.venue) is not None
    ]
    if cited_canon is not None and known and confirmed:
        return diff(
            DiffStatus.major, f"cited {cited_canon}, records list {', '.join(known)}"
        )
    if cited_canon is not None and known:
        s2_found = "; ".join(
            v.venue for v in versions if v.source == "semantic_scholar" and v.venue
        )
        return diff(
            DiffStatus.minor,
            f"could not confirm '{cited}'; Semantic Scholar lists: {s2_found}",
        )
    return diff(DiffStatus.minor, f"could not confirm '{cited}'; records list: {found}")


def compare_year(
    cited: int | None,
    cited_venue: str,
    versions: list[SourceRecord],
    *,
    title_authors_match: bool = False,
) -> FieldDiff:
    """Compare a cited year against the version matching the cited venue, then all.

    A year more than one off is major, unless ``title_authors_match`` (title
    and authors match exactly: a reprint or book chapter), then minor.
    """
    dated = [v for v in versions if v.year is not None]
    found = "; ".join(str(v.year) for v in dated)
    cited_str = "" if cited is None else str(cited)

    def diff(status: DiffStatus, note: str = "") -> FieldDiff:
        return FieldDiff(
            field="year", status=status, cited=cited_str, found=found, note=note
        )

    if cited is None:
        return diff(DiffStatus.unchecked, "no year in citation")
    if not dated:
        return diff(DiffStatus.unchecked, "no record lists a year")
    if is_preprint(cited_venue):
        same = [v for v in dated if is_preprint(v.venue)]
    else:
        same = [
            v
            for v in dated
            if v.venue and cited_venue and _same_venue(cited_venue, v.venue)
        ]
    if cited in {v.year for v in same or dated}:
        return diff(DiffStatus.match)
    listing = ", ".join(
        f"{v.year} ({_venue_label(v.venue)})" if v.venue else str(v.year) for v in dated
    )
    note = f"cited {cited}, records: {listing}"
    years = [v.year for v in dated if v.year is not None]
    if title_authors_match or any(abs(cited - y) <= 1 for y in years):
        return diff(DiffStatus.minor, note)
    return diff(DiffStatus.major, note)
