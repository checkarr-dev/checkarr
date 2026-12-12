import pytest

from arrcheck.refs.normalize import canonical_venue, is_preprint


@pytest.mark.parametrize(
    ("venue", "expected"),
    [
        (
            (
                "Proceedings of the 61st Annual Meeting of the Association for "
                "Computational Linguistics (Volume 1: Long Papers)"
            ),
            "ACL",
        ),
        (
            "Findings of the Association for Computational Linguistics: EMNLP 2023",
            "Findings-EMNLP",
        ),
        ("EMNLP (Findings)", "Findings-EMNLP"),
        ("Findings of ACL 2023", "Findings-ACL"),
        ("ACL (1)", "ACL"),
        ("Advances in Neural Information Processing Systems", "NeurIPS"),
        ("NIPS", "NeurIPS"),
        ("CoRR", "arXiv"),
        ("arXiv preprint arXiv:2303.08774", "arXiv"),
        (
            (
                "Proceedings of the 2019 Conference of the North American Chapter of the "
                "Association for Computational Linguistics: Human Language Technologies"
            ),
            "NAACL",
        ),
        ("Transactions of the Association for Computational Linguistics", "TACL"),
        ("Computational Linguistics", "CL"),
        ("Findings of ACL: EMNLP 2020", "Findings-EMNLP"),
        ("Findings of ACL: NAACL 2022", "Findings-NAACL"),
        ("Findings of the Association for Computational Linguistics", None),
        ("LREC-COLING 2024", "LREC-COLING"),
        ("LREC/COLING", "LREC-COLING"),
        ("COLING-ACL", "COLING-ACL"),
        ("Some Workshop on Things", None),
    ],
)
def test_canonical_venue(venue: str, expected: str | None) -> None:
    assert canonical_venue(venue) == expected


def test_is_preprint() -> None:
    assert is_preprint("CoRR")
    assert is_preprint("bioRxiv")
    assert is_preprint("SSRN Electronic Journal")
    assert not is_preprint("ACL")


def test_naacl_nations_of_the_americas() -> None:
    long = (
        "Proceedings of the 2025 Conference of the Nations of the Americas Chapter of "
        "the Association for Computational Linguistics: Human Language Technologies"
    )
    assert canonical_venue(long) == "NAACL"
    assert (
        canonical_venue(
            "Findings of the 2025 Conference of the Nations of the Americas Chapter "
            "of the Association for Computational Linguistics"
        )
        == "Findings-NAACL"
    )
