from arrcheck.refs.compare import compare_venue, compare_year
from arrcheck.refs.model import DiffStatus, SourceRecord


def _rec(venue: str = "", year: int | None = None) -> SourceRecord:
    return SourceRecord(
        source="dblp", identifier="x", title="T", venue=venue, year=year
    )


def test_venue_match_long_and_short() -> None:
    diff = compare_venue(
        "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics",
        [_rec("ACL (1)")],
    )
    assert diff.field == "venue"
    assert diff.status == DiffStatus.match


def test_venue_findings_vs_main_major() -> None:
    diff = compare_venue("ACL", [_rec("Findings of ACL 2023")])
    assert diff.status == DiffStatus.major
    assert "ACL" in diff.note and "Findings-ACL" in diff.note


def test_venue_preprint_but_published_minor() -> None:
    diff = compare_venue(
        "arXiv preprint arXiv:2303.08774", [_rec("CoRR"), _rec("EMNLP")]
    )
    assert diff.status == DiffStatus.minor
    assert diff.note == "cited as preprint; also published at EMNLP"
    assert diff.found == "CoRR; EMNLP"


def test_venue_unknown_unconfirmed_minor() -> None:
    diff = compare_venue("Some Workshop on Things", [_rec("ACL")])
    assert diff.status == DiffStatus.minor
    assert diff.note.startswith("could not confirm 'Some Workshop on Things'")


def test_venue_known_vs_unknown_minor() -> None:
    assert compare_venue("ACL", [_rec("Other Workshop")]).status == DiffStatus.minor


def test_venue_only_preprints_minor() -> None:
    diff = compare_venue("ACL", [_rec("CoRR")])
    assert diff.status == DiffStatus.minor
    assert diff.note.startswith("could not confirm 'ACL'")


def test_venue_same_unknown_string_match() -> None:
    diff = compare_venue("Some Workshop on Things", [_rec("some workshop on things")])
    assert diff.status == DiffStatus.match


def test_venue_unknown_contained_run_match() -> None:
    cases = [
        (
            "In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles.",
            "Symposium on Operating Systems Principles",
        ),
        ("Computers and Electrical Engineering, 128:110746.", "Computers & electrical engineering"),
        ("Proc. ACM Hum.-Comput. Interact., 6(CSCW2).", "Proc. ACM Hum. Comput. Interact."),
        ("Journal of Learning for Development", "Journal of Learning for Development, 12(2):439-445."),
    ]
    for cited, record in cases:
        assert compare_venue(cited, [_rec(record)]).status == DiffStatus.match, (cited, record)


def test_venue_short_contained_run_stays_minor() -> None:
    for cited, record in [
        ("Biometrics, 33(1):159-174.", "Biometrics"),
        ("Proceedings of the Workshop on Things", "Proceedings of"),
    ]:
        assert compare_venue(cited, [_rec(record)]).status == DiffStatus.minor, (cited, record)


def test_venue_run_must_be_contiguous() -> None:
    diff = compare_venue("Journal of Machine Systems Learning Research", [_rec("Journal of Systems Research")])
    assert diff.status == DiffStatus.minor


def test_venue_empty_and_missing() -> None:
    assert compare_venue("", [_rec("ACL")]).status == DiffStatus.unchecked
    diff = compare_venue("ACL", [_rec()])
    assert diff.status == DiffStatus.minor
    assert diff.note == "no record lists a venue"


def test_year_preprint_vs_proceedings() -> None:
    versions = [_rec("arXiv", 2023), _rec("ACL", 2024)]
    assert compare_year(2023, "arXiv", versions).status == DiffStatus.match
    minor = compare_year(2023, "ACL", versions)
    assert minor.status == DiffStatus.minor
    assert minor.note == "cited 2023, records: 2023 (arXiv), 2024 (ACL)"
    assert minor.found == "2023; 2024"
    assert compare_year(2020, "ACL", versions).status == DiffStatus.major
    assert compare_year(2025, "ACL", [_rec("ACL", 2024)]).status == DiffStatus.minor


def test_year_unchecked() -> None:
    assert compare_year(None, "ACL", [_rec("ACL", 2024)]).status == DiffStatus.unchecked
    assert compare_year(2024, "ACL", [_rec("ACL")]).status == DiffStatus.unchecked


def test_venue_findings_short_form_match() -> None:
    diff = compare_venue(
        "Findings of ACL: EMNLP 2020",
        [
            _rec("EMNLP (Findings)"),
            _rec("Findings of the Association for Computational Linguistics: EMNLP 2020"),
        ],
    )
    assert diff.status == DiffStatus.match


def test_venue_findings_bare_series_minor() -> None:
    diff = compare_venue(
        "Findings of the Association for Computational Linguistics",
        [_rec("NAACL-HLT (Findings)")],
    )
    assert diff.status == DiffStatus.minor


def test_venue_joint_conference_match() -> None:
    assert compare_venue("LREC 2024", [_rec("LREC/COLING")]).status == DiffStatus.match
    assert compare_venue("COLING 2006", [_rec("COLING-ACL")]).status == DiffStatus.match


def _s2(venue: str) -> SourceRecord:
    return SourceRecord(source="semantic_scholar", identifier="s", title="T", venue=venue)


S2_ACL = "Annual Meeting of the Association for Computational Linguistics"


def test_venue_disagreement_only_from_s2_minor() -> None:
    diff = compare_venue("Findings of ACL 2025", [_s2(S2_ACL)])
    assert diff.status == DiffStatus.minor
    assert diff.note == (
        f"could not confirm 'Findings of ACL 2025'; Semantic Scholar lists: {S2_ACL}"
    )


def test_venue_disagreement_confirmed_by_dblp_major() -> None:
    diff = compare_venue("Findings of ACL 2025", [_s2(S2_ACL), _rec("ACL (1)")])
    assert diff.status == DiffStatus.major


def test_venue_s2_agreement_match() -> None:
    diff = compare_venue("ACL", [_s2(S2_ACL)])
    assert diff.status == DiffStatus.match


def test_venue_s2_note_lists_only_s2_venues() -> None:
    other = SourceRecord(source="crossref", identifier="c", title="T", venue="Some Book")
    diff = compare_venue("Findings of ACL 2025", [_s2(S2_ACL), other])
    assert diff.status == DiffStatus.minor
    assert diff.note == (
        f"could not confirm 'Findings of ACL 2025'; Semantic Scholar lists: {S2_ACL}"
    )


def test_year_far_off_minor_when_title_and_authors_match() -> None:
    versions = [_rec("ACL", 2018)]
    diff = compare_year(2023, "ACL", versions, title_authors_match=True)
    assert diff.status == DiffStatus.minor
    assert compare_year(2023, "ACL", versions).status == DiffStatus.major
