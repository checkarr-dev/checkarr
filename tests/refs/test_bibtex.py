from pathlib import Path

import pytest

from arrcheck.refs.bibtex import parse_bib, read_bib, read_bibs

SAMPLE = Path(__file__).parent / "fixtures" / "sample.bib"


@pytest.fixture(scope="module")
def refs():
    return {r.key: r for r in read_bib(SAMPLE)}


def test_string_macro_and_concat():
    text = '@string{acl = "Proceedings of ACL"}\n@inproceedings{k, title={T}, booktitle = acl # " 2023"}'
    (ref,) = parse_bib(text)
    assert ref.venue == "Proceedings of ACL 2023"


def test_month_macro_ignored(refs):
    ref = refs["devlin2019bert"]
    assert ref.year == 2019
    assert ref.venue == "Proceedings of ACL 2019"


def test_nested_braces_title(refs):
    assert refs["devlin2019bert"].title.startswith("BERT: Pre-training")
    (ref,) = parse_bib("@article{k, title = {{BERT}: Pre-training}}")
    assert ref.title == "BERT: Pre-training"


def test_and_others_truncated(refs):
    ref = refs["devlin2019bert"]
    assert ref.authors == ["Devlin, Jacob", "Chang, Ming-Wei"]
    assert ref.authors_truncated is True
    assert ref.origin == "bib"
    assert "devlin2019bert" in ref.raw


def test_braced_corporate_author(refs):
    ref = refs["smith2023"]
    assert ref.authors == ["Barnes and Noble", "Müller, Hans"]
    assert ref.authors_truncated is False


def test_arxiv_from_eprint_and_url(refs):
    assert refs["smith2023"].arxiv_id == "2301.01234"
    assert refs["smith2023"].venue == "arXiv"
    assert refs["smith2023"].year == 2023
    assert refs["lee2020"].arxiv_id == "2005.00001"
    assert refs["lee2020"].year == 2020
    assert refs["lee2020"].venue == "Journal of Things"


def test_doi_from_url(refs):
    assert refs["devlin2019bert"].doi == "10.18653/v1/n19-1423"


def test_skips_string_preamble_comment(refs):
    assert set(refs) == {"devlin2019bert", "smith2023", "lee2020", "notitle"}


def test_malformed_raises():
    with pytest.raises(ValueError, match="line 3$"):
        parse_bib("@article{ok, title={A}}\n\n@article{bad, title = {unclosed\n")


def test_empty_raises():
    with pytest.raises(ValueError, match="no entries"):
        parse_bib("@comment{nothing}\n")


def test_no_title_kept(refs):
    ref = refs["notitle"]
    assert ref.title == ""
    assert ref.venue == ""
    assert ref.year == 2021


def test_literal_hash_kept():
    text = (
        "@article{a, title = {Programming in C# and F#}}\n"
        '@article{b, title = "Programming in C#",'
        " url = {https://doi.org/10.1000/xyz#abc}}"
    )
    a, b = parse_bib(text)
    assert a.title == "Programming in C# and F#"
    assert b.title == "Programming in C#"
    assert b.doi == "10.1000/xyz#abc"


def test_duplicate_key_first_wins():
    refs = parse_bib("@article{k, title={First}}\n@article{k, title={Second}}")
    assert [r.title for r in refs] == ["First"]


def test_duplicate_field_first_wins():
    (ref,) = parse_bib(
        "@misc{k, title={T}, url={https://arxiv.org/abs/2101.00001}, url={y}}"
    )
    assert ref.arxiv_id == "2101.00001"


def test_macro_in_any_field():
    (ref,) = parse_bib('@string{foo = "Large"}\n@article{k, title = foo # " Models"}')
    assert ref.title == "Large Models"


def test_nested_string_macro():
    text = (
        '@string{a = "ACL"}\n@string{b = "Proc. " # a}\n'
        '@inproceedings{k, title={T}, booktitle = b # " 2020"}'
    )
    (ref,) = parse_bib(text)
    assert ref.venue == "Proc. ACL 2020"


def test_malformed_no_library_log(caplog):
    with pytest.raises(ValueError):
        parse_bib("@article{bad, title = {unclosed\n")
    assert not [r for r in caplog.records if r.name.startswith("bibtexparser")]


def test_escaped_quote_in_author():
    (ref,) = parse_bib(
        '@article{k, title={T}, author = "M\\"uller, Hans and Smith, J"}'
    )
    assert ref.authors == ["Müller, Hans", "Smith, J"]


def test_escaped_quote_in_title():
    (ref,) = parse_bib('@article{k, title = "Quote \\" inside"}')
    assert ref.title == 'Quote " inside'


def test_escaped_brace_in_title():
    (ref,) = parse_bib("@article{k, title = {a \\{ b}}")
    assert ref.title == "a b"


def test_punctuation_only_author_dropped():
    (ref,) = parse_bib("@misc{k, title={T}, author = {{NVIDIA} and {:}}}")
    assert ref.authors == ["NVIDIA"]


def test_string_macro_shared_across_files(tmp_path):
    strings = tmp_path / "strings.bib"
    strings.write_text('@string{acl = "Proceedings of ACL"}\n', encoding="utf-8")
    refs = tmp_path / "refs.bib"
    refs.write_text("@inproceedings{a, title = {T}, booktitle = acl}\n", encoding="utf-8")
    (ref,) = read_bibs([strings, refs])
    assert ref.venue == "Proceedings of ACL"


def test_string_macro_redefined_applies_to_later_entries(tmp_path):
    first = tmp_path / "a.bib"
    first.write_text('@string{v = "Earlier"}\n', encoding="utf-8")
    second = tmp_path / "b.bib"
    second.write_text(
        "@misc{a, title = {A}, howpublished = v}\n"
        '@string{v = "Later"}\n'
        "@misc{b, title = {B}, howpublished = v}\n",
        encoding="utf-8",
    )
    assert [r.venue for r in read_bibs([first, second])] == ["Earlier", "Later"]


def test_string_macro_redefined_in_same_file():
    refs = parse_bib(
        '@string{v = "Old"}\n@misc{a, title = {A}, howpublished = v}\n'
        '@string{v = "New"}\n@misc{b, title = {B}, howpublished = v}\n'
    )
    assert [r.venue for r in refs] == ["Old", "New"]
