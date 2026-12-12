import pytest

import itertools

from arrcheck.refs.compare import STOPWORDS, compare_title
from arrcheck.refs.model import DiffKind, DiffStatus, TitleLevel


def test_stopwords_exact():
    expected = {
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
    assert expected == STOPWORDS


def test_l0_braces_case():
    level, diff = compare_title(
        "{BERT}: Pre-training of Deep Bidirectional Transformers",
        "BERT: pre-training of deep bidirectional transformers",
    )
    assert level is TitleLevel.L0
    assert diff.status is DiffStatus.match
    assert diff.field == "title"
    assert diff.cited == "{BERT}: Pre-training of Deep Bidirectional Transformers"


def test_l1_hyphen_space():
    for a, b in itertools.permutations(["Pre-Training", "Pretraining"], 2):
        level, diff = compare_title(a, b)
        assert level is TitleLevel.L1, (a, b)
        assert diff.status is DiffStatus.match
    for a, b in itertools.permutations(["Pretraining", "Pre Training"], 2):
        assert compare_title(a, b)[0] is TitleLevel.L1, (a, b)
    # Hyphen and space tokenize identically, so the first level (L0) already applies.
    assert compare_title("Pre-Training", "Pre Training")[0] is TitleLevel.L0


def test_l2_stopwords_plural():
    level, diff = compare_title(
        "A Survey of Large Language Models", "Survey on Large Language Model"
    )
    assert level is TitleLevel.L2
    assert diff.status is DiffStatus.minor
    assert "models" in diff.note and "of" in diff.note


def test_l3_subtitle():
    level, diff = compare_title(
        "LoRA", "LoRA: Low-Rank Adaptation of Large Language Models"
    )
    assert level is TitleLevel.L3
    assert diff.status is DiffStatus.minor
    assert diff.note == "subtitle added"


def test_l3_subtitle_omitted():
    level, diff = compare_title(
        "LoRA: Low-Rank Adaptation of Large Language Models", "LoRA"
    )
    assert level is TitleLevel.L3
    assert diff.note == "subtitle omitted"


def test_l3_main_title_added():
    level, diff = compare_title(
        "Eliminating noise in logit space for robust token sampling of llm",
        "Top-nσ: Eliminating Noise in Logit Space for Robust Token Sampling of LLM",
        cited_from_pdf=True,
    )
    assert level is TitleLevel.L3
    assert diff.status is DiffStatus.minor
    assert diff.note == "main title added"


def test_short_subtitle_alone_is_not_l3():
    level, _ = compare_title("A survey", "Transformers: A Survey")
    assert level is TitleLevel.L5


def test_infinity_symbol_spelled_out():
    level, diff = compare_title(
        "Infinity bench: Extending long context evaluation beyond 100k tokens",
        "∞Bench: Extending Long Context Evaluation Beyond 100K Tokens",
        cited_from_pdf=True,
    )
    assert level is TitleLevel.L1
    assert diff.status is DiffStatus.match


def test_l4_spelling():
    level, diff = compare_title("Atention is all you need", "Attention is all you need")
    assert level is TitleLevel.L4
    assert diff.status is DiffStatus.minor
    assert len(diff.items) == 1
    item = diff.items[0]
    assert (item.kind, item.cited, item.found, item.position) == (
        DiffKind.spelling,
        "atention",
        "attention",
        1,
    )


def test_l5_word_changed():
    level, diff = compare_title("Few-Shot Learners", "Zero-Shot Learners")
    assert level is TitleLevel.L5
    assert diff.status is DiffStatus.major
    pairs = {(i.kind, i.cited or i.found) for i in diff.items}
    assert pairs == {(DiffKind.word_removed, "few"), (DiffKind.word_added, "zero")}


def test_l4_requires_equal_word_count():
    level, _ = compare_title(
        "Atention is all you need", "Attention is all you really need"
    )
    assert level is TitleLevel.L5


def test_short_word_typo_is_l5():
    level, _ = compare_title("BERT", "BART")
    assert level is TitleLevel.L5


def test_pdf_lowercased_title():
    level, diff = compare_title(
        "Gpt-4 technical report", "GPT-4 Technical Report", cited_from_pdf=True
    )
    assert level is TitleLevel.L0
    assert diff.status is DiffStatus.match


def test_l2_plural_pairs():
    pairs = [
        ("Learning Rules", "Learning Rule"),
        ("A Survey of Images", "Survey on Image"),
        ("Bias in Embeddings", "Biases in Embeddings"),
        ("Case Studies", "Case Study"),
        ("Multilingual Languages", "Multilingual Language"),
    ]
    for cited, found in pairs:
        level, diff = compare_title(cited, found)
        assert level is TitleLevel.L2, (cited, found)
        assert diff.status is DiffStatus.minor


def test_l3_en_dash_subtitle():
    assert compare_title("Foo -- Bar Baz", "Foo")[1].note == "subtitle omitted"
    assert compare_title("Foo", "Foo \u2013 Bar Baz")[0] is TitleLevel.L3


def test_l5_reorder_note():
    level, diff = compare_title("Large Language Models", "Language Models Large")
    assert level is TitleLevel.L5
    assert diff.note == "word order differs"
    assert diff.items == []


def test_l3_subtitle_with_pdf_hyphen_rejoin():
    level, _ = compare_title(
        "Self- expression on social media: a study of posts",
        "Self-Expression on Social Media",
        cited_from_pdf=True,
    )
    assert level == TitleLevel.L3


@pytest.mark.parametrize(
    ("cited", "found", "note"),
    [
        ("Gemma 3", "Gemma 3 Technical Report", "'technical report' added"),
        ("GPT-4o System Card", "GPT-4o", "'system card' omitted"),
        ("Claude 3 model card", "Claude 3 Model Card", ""),
    ],
)
def test_generic_report_suffix_is_minor(cited, found, note):
    level, diff = compare_title(cited, found, cited_from_pdf=True)
    if note:
        assert level is TitleLevel.L3
        assert diff.status is DiffStatus.minor
        assert diff.note == note
    else:
        assert diff.status is DiffStatus.match


def test_other_missing_trailing_words_stay_major():
    level, _ = compare_title("Gemma 3", "Gemma 3 Vision Encoder")
    assert level is TitleLevel.L5
