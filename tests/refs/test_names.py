import pytest

from arrcheck.refs.normalize import parse_name


@pytest.mark.parametrize(
    ("raw", "last", "initial"),
    [
        ("van der Berg, Jan", "vanderberg", "j"),
        ("Jan van der Berg", "vanderberg", "j"),
        ("Martin Luther King, Jr.", "king", "m"),
        ("Wei Wang 0001", "wang", "w"),
        ('M{\\"u}ller, Thomas', "muller", "t"),
    ],
)
def test_parse_name(raw: str, last: str, initial: str) -> None:
    name = parse_name(raw)
    assert name.raw == raw
    assert name.last == last
    assert name.initial == initial


@pytest.mark.parametrize(
    ("raw", "last", "initial"),
    [
        ("John DE Gabrieli", "gabrieli", "j"),
        ("Christopher FO Gabrieli", "gabrieli", "c"),
        ("Ana de la Cruz", "delacruz", "a"),
    ],
)
def test_upper_case_initials_are_not_particles(raw: str, last: str, initial: str) -> None:
    name = parse_name(raw)
    assert name.last == last
    assert name.initial == initial


def test_upper_case_initials_match_in_compare() -> None:
    from arrcheck.refs.compare import compare_authors
    from arrcheck.refs.model import DiffStatus

    diff = compare_authors(["John DE Gabrieli"], False, None, ["J. Gabrieli"])
    assert diff.status == DiffStatus.match


@pytest.mark.parametrize(
    ("upper", "mixed"),
    [("JOHN DE SOUZA", "John de Souza"), ("LUDWIG VAN BEETHOVEN", "Ludwig van Beethoven")],
)
def test_all_caps_names_keep_particles(upper: str, mixed: str) -> None:
    from arrcheck.refs.compare import compare_authors
    from arrcheck.refs.model import DiffStatus

    assert parse_name(upper).last == parse_name(mixed).last
    assert compare_authors([mixed], False, None, [upper]).status == DiffStatus.match
