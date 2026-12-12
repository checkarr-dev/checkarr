import pytest

from arrcheck.refs.normalize import (
    compact,
    extract_arxiv_id,
    extract_doi,
    fold,
    strip_markup,
    title_tokens,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("{BERT}: Pre-training", "BERT: Pre-training"),
        ("\\emph{Deep} \\textsc{nets}", "Deep nets"),
        ('M{\\"u}ller', "Müller"),
        ('{\\"U}ber', "Über"),
        ("A \\& B", "A & B"),
        ("1--2", "1–2"),
        ("<i>x</i> &amp; y", "x & y"),
        ("$\\alpha$-net", "alpha-net"),
        ("{\\L}ukasz", "Łukasz"),
        ("Stra{\\ss}e", "Straße"),
    ],
)
def test_strip_markup(raw, expected):
    assert strip_markup(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Ł{}ukasz Øresund ﬁne Straße Æsir", "lukasz oresund fine strasse aesir"),
        ("α-Net", "alpha-net"),
        ("‘a’ “b”", "'a' 'b'"),
        ("a‐b‑c–d—e", "a-b-c-d-e"),
        ("J{\\o}rgensen", "jorgensen"),
        ("Ad{\\i}var", "adivar"),
        ('{\\aa}ngstr{\\"o}m', "angstrom"),
        ("$\\varepsilon$-greedy", "epsilon-greedy"),
        ("ε-greedy", "epsilon-greedy"),
        ("$\\varphi$", "phi"),
        ("J\\o rgensen", "jorgensen"),
        ("Bj\\o rn", "bjorn"),
        ("Stra\\ss e", "strasse"),
        ("\\L ukasz", "lukasz"),
        ("Ad\\i var", "adivar"),
        ("∞Bench", "infinitybench"),
        ("$\\infty$Bench", "infinitybench"),
        ("Top-n\U0001d70e", "top-nsigma"),  # mathematical italic small sigma
    ],
)
def test_fold(raw, expected):
    assert fold(raw) == expected


def test_title_tokens():
    assert title_tokens("Pre-Training of {D}eep  Nets.") == ["pre", "training", "of", "deep", "nets"]
    assert title_tokens("multi- lingual models", from_pdf=True) == ["multilingual", "models"]
    assert title_tokens("multi- lingual models") == ["multi", "lingual", "models"]
    assert title_tokens("The \\LaTeX Companion") == ["the", "latex", "companion"]
    assert title_tokens("\\alpha divergence") == ["alpha", "divergence"]
    forms = {compact(title_tokens(t)) for t in ("Pre-Training", "Pretraining", "Pre Training")}
    assert forms == {"pretraining"}


@pytest.mark.parametrize(
    ("text", "doi", "arxiv"),
    [
        ("https://doi.org/10.18653/V1/2023.ACL-LONG.1.", "10.18653/v1/2023.acl-long.1", ""),
        ("arXiv:2303.08774v2", "", "2303.08774"),
        ("https://arxiv.org/abs/cs/0601001", "", "cs/0601001"),
        ("10.48550/arXiv.2305.13245", "", "2305.13245"),
    ],
)
def test_extract_ids(text, doi, arxiv):
    assert extract_doi(text) == doi
    assert extract_arxiv_id(text) == arxiv


def test_fold_drops_pdftex_spacing_accents():
    assert fold("Sta\u00b4nczak") == "stanczak"
    assert fold("na\u00a8ive \u02c6x \u02c7s \u02d8a \u02d9z \u02dau \u02dbe \u02dcn \u02ddo \u00b8c") == (
        "naive x s a z u e n o c"
    )


@pytest.mark.parametrize(
    "text",
    ["CoRR, abs/2110.03504.", "ArXiv, abs/2110.03504", "CoRR abs/2110.03504"],
)
def test_extract_arxiv_corr_abs(text):
    assert extract_arxiv_id(text) == "2110.03504"
