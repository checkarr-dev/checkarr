import pytest

from arrcheck.refs.compare import (
    author_overlap,
    compare_authors,
    is_organisation_author,
)
from arrcheck.refs.model import DiffKind, DiffStatus


def _cmp(cited, found, truncated=False, count=None):
    return compare_authors(cited, truncated, count, found)


def test_same_authors_match() -> None:
    diff = _cmp(["J. Devlin", "M.-W. Chang"], ["Jacob Devlin", "Ming-Wei Chang"])
    assert diff.field == "authors"
    assert diff.status == DiffStatus.match
    assert diff.cited == "J. Devlin; M.-W. Chang"
    assert diff.found == "Jacob Devlin; Ming-Wei Chang"
    assert diff.items == []


@pytest.mark.parametrize(
    ("cited", "found"),
    [
        ('M{\\"u}ller', "Müller"),
        ("Lukasz Kaiser", "Łukasz Kaiser"),
        ("de la Cruz, Ana", "Ana De La Cruz"),
        ("Li, Wei", "Wei Li"),
    ],
)
def test_accents_and_latex_match(cited: str, found: str) -> None:
    assert _cmp([cited], [found]).status == DiffStatus.match


def test_misspelled_author() -> None:
    diff = _cmp(["Jane Doe", "John Smyth"], ["Jane Doe", "John Smith"])
    assert diff.status == DiffStatus.minor
    assert len(diff.items) == 1
    item = diff.items[0]
    assert (item.kind, item.position, item.cited, item.found) == (
        DiffKind.spelling,
        2,
        "John Smyth",
        "John Smith",
    )


def test_swapped_letters_with_initial_are_misspelling() -> None:
    diff = _cmp(["Boaz Barak", "Alec Heylar"], ["Boaz Barak", "A. Helyar"])
    assert diff.status == DiffStatus.minor
    [item] = diff.items
    assert (item.kind, item.cited, item.found) == (DiffKind.spelling, "Alec Heylar", "A. Helyar")


def test_replaced_author_same_surname_other_initial() -> None:
    diff = _cmp(["A. Smith"], ["J. Smith"])
    assert diff.status == DiffStatus.major
    kinds = {i.kind: i for i in diff.items}
    assert kinds[DiffKind.not_in_record].position == 1
    assert DiffKind.missing_from_citation in kinds


def test_dropped_author() -> None:
    diff = _cmp(["Jane Doe", "John Smith"], ["Jane Doe", "Li Wei", "John Smith"])
    assert diff.status == DiffStatus.major
    assert len(diff.items) == 1
    item = diff.items[0]
    assert item.kind == DiffKind.missing_from_citation
    assert item.found == "Li Wei"
    assert item.position == 2
    assert "Li Wei" in diff.note


def test_added_author() -> None:
    diff = _cmp(["Jane Doe", "X Y", "John Smith"], ["Jane Doe", "John Smith"])
    assert diff.status == DiffStatus.major
    assert len(diff.items) == 1
    assert diff.items[0].kind == DiffKind.not_in_record
    assert diff.items[0].position == 2
    assert diff.items[0].cited == "X Y"


RECORD5 = [
    "Josh Achiam",
    "Steven Adler",
    "Sandhini Agarwal",
    "Lama Ahmad",
    "Ilge Akkaya",
]


def test_truncated_others() -> None:
    diff = _cmp(["Josh Achiam", "Steven Adler"], RECORD5, truncated=True)
    assert diff.status == DiffStatus.minor
    assert [i.kind for i in diff.items] == [DiffKind.truncated]


def test_acl_and_n_others_count() -> None:
    cited = ["Josh Achiam", "Steven Adler"]
    assert _cmp(cited, RECORD5, truncated=True, count=3).status == DiffStatus.minor
    diff = _cmp(cited, RECORD5, truncated=True, count=10)
    assert diff.status == DiffStatus.minor
    assert DiffKind.missing_from_citation in [i.kind for i in diff.items]
    assert "citation says 10 more authors" in diff.note
    same = _cmp(cited, cited, truncated=True, count=3)
    assert same.status == DiffStatus.minor
    assert [i.kind for i in same.items] == [DiffKind.missing_from_citation]


def test_reordered() -> None:
    diff = _cmp(["John Smith", "Jane Doe"], ["Jane Doe", "John Smith"])
    assert diff.status == DiffStatus.minor
    assert [i.kind for i in diff.items] == [DiffKind.order]


def test_name_swap() -> None:
    diff = _cmp(["Wei Li"], ["Li Wei"])
    assert diff.status == DiffStatus.minor
    assert [i.kind for i in diff.items] == [DiffKind.spelling]
    assert "given/family order" in diff.note


def test_unchecked_when_empty() -> None:
    assert _cmp([], ["A B"]).status == DiffStatus.unchecked
    assert _cmp(["A B"], []).status == DiffStatus.unchecked


def test_author_overlap() -> None:
    assert author_overlap([], ["Jane Doe"]) == 0.0
    assert author_overlap(
        ["Jane Doe", "John Smyth", "X Y"], ["Jane Doe", "John Smith"]
    ) == pytest.approx(2 / 3)


def test_gpt4_extra_leading_group_author_minor() -> None:
    cited = ["Josh Achiam", "Steven Adler", "Sandhini Agarwal"]
    found = ["OpenAI", *cited, *[f"Person{i} Surname{i}" for i in range(50)]]
    diff = _cmp(cited, found, truncated=True)
    assert diff.status == DiffStatus.minor
    missing = [i for i in diff.items if i.kind == DiffKind.missing_from_citation]
    assert [i.found for i in missing] == ["OpenAI"]  # minor: group author
    assert "group author" in diff.note


def test_llama3_extra_leading_person_one_major_item() -> None:
    cited = ["Abhimanyu Dubey", "Abhinav Jauhri"]
    found = ["Aaron Grattafiori", *cited, *[f"Person{i} Surname{i}" for i in range(40)]]
    diff = _cmp(cited, found, truncated=True)
    assert diff.status == DiffStatus.major
    missing = [i for i in diff.items if i.kind == DiffKind.missing_from_citation]
    assert len(missing) == 1
    assert missing[0].position == 1
    assert missing[0].found == "Aaron Grattafiori"
    assert [i.kind for i in diff.items].count(DiffKind.truncated) == 1


def test_qwen_cited_as_group_author_minor() -> None:
    found = ["An Yang", "Baosong Yang", *[f"Person{i} Surname{i}" for i in range(20)]]
    diff = _cmp(["QwenTeam"], found)
    assert diff.status == DiffStatus.minor
    assert "cited as group author" in diff.note
    nir = [i for i in diff.items if i.kind == DiffKind.not_in_record]
    assert [(i.position, i.cited) for i in nir] == [(1, "QwenTeam")]


def test_note_lists_at_most_five_names_per_kind() -> None:
    found = ["Ann Lee", *[f"Person{i} Surname{i}" for i in range(30)]]
    diff = _cmp(["Ann Lee"], found)
    assert diff.status == DiffStatus.major
    missing = [i for i in diff.items if i.kind == DiffKind.missing_from_citation]
    assert len(missing) == 30
    assert "Surname4" in diff.note
    assert "Surname5" not in diff.note
    assert "and 25 more" in diff.note


@pytest.mark.parametrize(
    ("cited", "found"),
    [
        (["Jane Doe"], ["Jane Doe", "Mausam"]),
        (["Jane Doe", "Mausam"], ["Jane Doe"]),
        (["Fake", "F", "Bogus", "B"], ["Jacob Devlin", "Ming-Wei Chang"]),
    ],
)
def test_mononyms_and_initials_are_persons(cited, found) -> None:
    assert _cmp(cited, found).status == DiffStatus.major


def test_trailing_group_author_counts_toward_truncated_count() -> None:
    diff = _cmp(
        ["Jane Doe", "Bob Lee"],
        ["Jane Doe", "Bob Lee", "A B", "C D", "OpenAI"],
        truncated=True,
        count=3,
    )
    assert diff.status == DiffStatus.minor


@pytest.mark.parametrize(
    ("cited", "found"),
    [
        ("Da San Martino, Giovanni", "Giovanni Da San Martino"),
        ("Gómez Rodríguez, José", "José Gómez Rodríguez"),
        ("Flor Miriam Plaza-del Arco", "Flor Miriam Plaza Del Arco"),
        ("OpenAI Aaron Jaech", "Aaron Jaech"),
        ("Kimi Team Yifan Bai", "Yifan Bai"),
        ("Yaser Jaradeh", "Mohamad Yaser Jaradeh"),
        ("J Scott McCarley", "S. Mccarley"),
        ("Karolina Sta\u00b4nczak", "Karolina Stańczak"),
        ("Gł\u02dbabi\u00b4nska, Anna", "Anna Głąbińska"),
    ],
)
def test_multiword_glued_and_middle_names_match(cited: str, found: str) -> None:
    assert _cmp([cited], [found]).status == DiffStatus.match


def test_different_initial_same_surname_stays_major() -> None:
    assert _cmp(["Kevin Smith"], ["John Smith"]).status == DiffStatus.major
    assert _cmp(["K. A. Smith"], ["J. B. Smith"]).status == DiffStatus.major


def test_exact_given_name_preferred_over_shared_initial() -> None:
    diff = _cmp(
        ["Plaza-del-Arco, Flor Miriam", "Paoli, Susanna", "Cercas Curry, Alba", "Hovy, Dirk"],
        [
            "Flor Miriam Plaza-del-Arco",
            "Amanda Cercas Curry",
            "Susanna Paoli",
            "Alba Cercas Curry",
            "Dirk Hovy",
        ],
    )
    assert diff.status == DiffStatus.major
    missing = [i for i in diff.items if i.kind == DiffKind.missing_from_citation]
    assert [(i.position, i.found) for i in missing] == [(2, "Amanda Cercas Curry")]


@pytest.mark.parametrize(
    "group", ["Gemma Team", "Llama Team", "Qwen Team", "BIG bench authors"]
)
def test_multi_word_group_author_cited_for_full_record(group: str) -> None:
    diff = _cmp([group], [group, "Aishwarya Kamath", "Johan Ferret"])
    assert diff.status == DiffStatus.minor
    assert "cited as group author" in diff.note


def test_group_author_cited_without_record_group() -> None:
    diff = _cmp(["Gemma Team"], ["Aishwarya Kamath", "Johan Ferret"])
    assert diff.status == DiffStatus.minor


@pytest.mark.parametrize("name", ["Meta AI Research", "Jane Groupman"])
def test_person_like_multi_word_names_not_groups(name: str) -> None:
    diff = _cmp(["Jane Doe"], ["Jane Doe", name])
    assert diff.status == DiffStatus.major


@pytest.mark.parametrize(
    ("cited", "found"),
    [
        ("Pedro Cuenca", "Pedro Manuel Cuenca Jiménez"),
        ("Pedro Manuel Cuenca Jiménez", "Pedro Cuenca"),
        ("Cuenca Jiménez, Pedro", "Pedro Cuenca"),
        ("Diogo Almeida", "Diogo Moitinho de Almeida"),
        ("Keivan Alizadeh", "Keivan Alizadeh-Vahid"),
        ("Keivan Alizadeh-Vahid", "Keivan Alizadeh"),
        ("N. A. Moubayed", "Noura Al Moubayed"),
    ],
)
def test_part_of_multi_part_surname_matches(cited: str, found: str) -> None:
    assert _cmp([cited], [found]).status == DiffStatus.match


@pytest.mark.parametrize(
    ("cited", "found"),
    [
        ("John Smith", "John Smithson"),
        ("Pedro Cuenca", "Maria Cuenca Jiménez"),
        ("Keivan Alizadeh", "Reza Alizadeh-Vahid"),
    ],
)
def test_surname_part_needs_whole_word_and_initial(cited: str, found: str) -> None:
    assert _cmp([cited], [found]).status == DiffStatus.major


def test_whole_surname_preferred_over_part() -> None:
    diff = _cmp(
        ["Pedro Cuenca", "Pedro Cuenca Jiménez"],
        ["Pedro Cuenca Jiménez", "Pedro Cuenca"],
    )
    assert diff.status == DiffStatus.minor
    assert diff.note == "author order differs"


def test_swapped_name_with_initials_is_minor() -> None:
    # "E. Haihong" and "H. E": family name E, given name Haihong, in both orders.
    diff = _cmp(["E. Haihong", "Peiqing Niu"], ["H. E", "Pei-Qing Niu"])
    assert diff.status == DiffStatus.minor
    assert [i.kind for i in diff.items] == [DiffKind.spelling]


def test_organisation_only_record_is_minor() -> None:
    # The record names only the group; the citation lists its members.
    diff = _cmp(["DeepSeek-AI", "Daya Guo", "Dejian Yang"], ["DeepSeek-AI"])
    assert diff.status == DiffStatus.minor


def test_different_people_still_major_against_organisation_record() -> None:
    diff = _cmp(["Jane Doe"], ["Smith Lab", "John Roe"])
    assert diff.status == DiffStatus.major


@pytest.mark.parametrize(
    "name",
    ["Inclusion AI", "Mistral AI", "Black Forest Labs", "Smith Lab", "Allen Institute for AI"],
)
def test_ai_and_lab_names_are_organisations(name: str) -> None:
    assert is_organisation_author(name)


@pytest.mark.parametrize("name", ["Universidad del Quindío", "Stanford University"])
def test_institutions_are_organisations_only_as_record_authors(name: str) -> None:
    assert is_organisation_author(name, record=True)
    assert not is_organisation_author(name)


@pytest.mark.parametrize("name", ["Jun Ai", "Ai Lin", "Ai Lin Chen", "JUN AI"])
def test_people_named_ai_are_not_organisations(name: str) -> None:
    assert not is_organisation_author(name)


def test_institution_cited_as_author_is_major() -> None:
    # A citation naming a university instead of the paper's authors.
    diff = _cmp(["University of Oxford"], ["Ashish Vaswani", "Noam Shazeer"])
    assert diff.status == DiffStatus.major


def test_institution_listed_as_record_author_minor() -> None:
    diff = _cmp(
        ["Camilo Andrés Bonilla Carvajal"],
        ["Universidad del Quindío", "Camilo Andrés Bonilla Carvajal"],
    )
    assert diff.status == DiffStatus.minor


def test_cited_group_authors_ending_in_ai_minor() -> None:
    diff = _cmp(["Ling Team", "Inclusion AI"], ["Ling Team", "Ang Li", "Ben Liu"])
    assert diff.status == DiffStatus.minor


def test_record_lab_author_not_cited_minor() -> None:
    diff = _cmp(["Andreas Blattmann"], ["Black Forest Labs", "Andreas Blattmann"])
    assert diff.status == DiffStatus.minor


def test_group_glued_onto_record_first_author_minor() -> None:
    # The record glues the group onto the first author: "Qwen An Yang".
    diff = _cmp(
        ["Qwen", "An Yang", "Baosong Yang"],
        ["Qwen An Yang", "Bao-Song Yang", "Bei-Chen Zhang"],
        truncated=True,
    )
    assert diff.status == DiffStatus.minor
    assert "cited group authors not in record: 1 'Qwen'" in diff.note


def test_person_prefix_of_unmatched_record_name_stays_major() -> None:
    diff = _cmp(["Jane", "Bob Lee"], ["Jane Doe", "Bob Lee"])
    assert diff.status == DiffStatus.major


def test_truncated_citation_skipping_a_middle_author_minor() -> None:
    diff = _cmp(
        ["Oriol Vinyals", "Charles Blundell", "Timothy Lillicrap", "Daan Wierstra"],
        [
            "O. Vinyals",
            "C. Blundell",
            "T. Lillicrap",
            "K. Kavukcuoglu",
            "D. Wierstra",
        ],
        truncated=True,
    )
    assert diff.status == DiffStatus.minor
    assert "citation truncated; 1 record authors not listed" in diff.note
    [item] = [i for i in diff.items if i.kind == DiffKind.truncated]
    assert item.found == "K. Kavukcuoglu"


def test_untruncated_citation_skipping_a_middle_author_major() -> None:
    diff = _cmp(["Ann Lee", "Bo Wu"], ["Ann Lee", "Cy Dee", "Bo Wu"])
    assert diff.status == DiffStatus.major


def test_truncated_citation_with_unmatched_person_keeps_middle_gap_major() -> None:
    diff = _cmp(
        ["Ann Lee", "Bo Wu", "Zed Quill"],
        ["Ann Lee", "Cy Dee", "Bo Wu", "Eve Fox"],
        truncated=True,
    )
    assert diff.status == DiffStatus.major
    assert "record authors not cited: 2 'Cy Dee'" in diff.note


def test_skipped_middle_author_counts_toward_stated_count() -> None:
    diff = _cmp(
        ["Ann Lee", "Bo Wu"],
        ["Ann Lee", "Cy Dee", "Bo Wu", "Eve Fox"],
        truncated=True,
        count=2,
    )
    assert diff.status == DiffStatus.minor
    assert "citation says" not in diff.note


YING_FORMS = [["Rex Ying", "Zhitao Ying"], ["Jure Leskovec"]]
BAGNELL_FORMS = [
    ["Stéphane Ross"],
    ["Geoffrey J. Gordon"],
    ["Drew Bagnell", "J. Andrew Bagnell", "James A. Bagnell", "James Andrew Bagnell"],
]


@pytest.mark.parametrize(
    ("cited", "found", "forms"),
    [
        (["Zhitao Ying", "Jure Leskovec"], ["R. Ying", "Jure Leskovec"], YING_FORMS),
        (
            ["Stéphane Ross", "Geoffrey Gordon", "Drew Bagnell"],
            ["S. Ross", "G. Gordon", "J. Bagnell"],
            BAGNELL_FORMS,
        ),
        (["Katie Zhao"], ["Yang Zhao"], [["Yang Katie Zhao", "Yang Zhao"]]),
    ],
)
def test_another_dblp_name_form_of_the_record_author_matches(
    cited: list[str], found: list[str], forms: list[list[str]]
) -> None:
    assert _cmp(cited, found).status == DiffStatus.major
    diff = compare_authors(cited, False, None, found, name_forms=forms)
    assert diff.status == DiffStatus.match
    assert diff.items == []
    assert "same person in DBLP" in diff.note


def test_dblp_name_form_note_names_both_forms() -> None:
    diff = compare_authors(
        ["Zhitao Ying", "Jure Leskovec"],
        False,
        None,
        ["R. Ying", "Jure Leskovec"],
        name_forms=YING_FORMS,
    )
    assert diff.note == (
        "author 1: cited 'Zhitao Ying', record 'R. Ying' (same person in DBLP)"
    )


def test_name_not_among_dblp_forms_stays_major() -> None:
    diff = compare_authors(
        ["Jane Ying", "Jure Leskovec"],
        False,
        None,
        ["R. Ying", "Jure Leskovec"],
        name_forms=YING_FORMS,
    )
    assert diff.status == DiffStatus.major
    assert [i.kind for i in diff.items] == [
        DiffKind.not_in_record,
        DiffKind.missing_from_citation,
    ]


def test_dblp_name_form_needs_an_unmatched_record_author() -> None:
    # "R. Ying" is already cited; "Zhitao Ying" cannot take its place again.
    diff = compare_authors(
        ["Rex Ying", "Zhitao Ying"],
        False,
        None,
        ["R. Ying", "Jure Leskovec"],
        name_forms=YING_FORMS,
    )
    assert diff.status == DiffStatus.major
    assert DiffKind.not_in_record in [i.kind for i in diff.items]
