"""Checklist suggestions from a local LLM that reads the paper section by section."""

from __future__ import annotations

from typing import Any

import pytest

from arrcheck.local_llm import LocalLLM
from arrcheck.precheck.form import load_form
from arrcheck.precheck.llm_suggest import llm_suggest, min_context, section_chunks
from tests.precheck.builders import make_ms

FORM = load_form("arr-2026")
LOOKUP_IDS = {i.item_id for i in FORM.items if i.has_answer and i.lookup}

INTRO = "We study sentiment in tweets from three countries, all of them written in English."
LIMITS = (
    "Our study is limited to six languages and two model sizes, "
    "so the claims may not transfer to other settings."
)
RISKS = "A sentiment model of this kind could be misused to profile individual users."
REFERENCE = "Smith. 2020. The MIT License and data release notes."


class FakeLLM:
    """Answers each call from a script keyed by the section title in the prompt."""

    def __init__(self, replies: dict[str, dict[str, Any] | None]) -> None:
        self.replies = replies
        self.users: list[str] = []

    def chat_json(
        self, system: str, user: str, max_tokens: int, require: Any = None
    ) -> dict[str, Any] | None:
        self.users.append(user)
        title = user.splitlines()[0].removeprefix("Section: ")
        return self.replies.get(title, {"answers": []})


def _ms():
    return make_ms(
        [
            ("1", "Introduction", 1, [INTRO]),
            ("limitations", "Limitations", 9, [LIMITS]),
            ("ethics", "Ethics Statement", 9, [RISKS]),
            ("references", "References", 10, [REFERENCE]),
        ]
    )


def _run(replies: dict[str, dict[str, Any] | None], ms=None, **kwargs: Any):
    fake = FakeLLM(replies)
    client: LocalLLM = fake  # type: ignore[assignment]
    return llm_suggest(ms or _ms(), FORM, client, **kwargs), fake


def _answer(item_id: str, quote: str, reason: str = "") -> dict[str, str]:
    return {"item_id": item_id, "quote": quote, "reason": reason}


def test_found_quote_is_grounded() -> None:
    result, _ = _run(
        {"Limitations": {"answers": [_answer("A1", LIMITS, "States the limits.")]}}
    )
    a1 = result["A1"]
    assert a1.status == "found"
    assert a1.reason == "States the limits."
    assert a1.sections == ["Limitations"]
    assert len(a1.locations) == 1
    assert a1.locations[0].page == 9
    assert a1.locations[0].bbox is not None
    assert a1.locations[0].quote == LIMITS


def test_invented_quote_not_grounded() -> None:
    invented = "We release all code under the Apache license for any use."
    result, _ = _run({"Introduction": {"answers": [_answer("B2", invented, "Gives a license.")]}})
    b2 = result["B2"]
    assert b2.status == "not_grounded"
    assert b2.reason == ""
    assert b2.locations == [] and b2.sections == []


def test_nothing_found() -> None:
    result, fake = _run({})
    assert set(result) == LOOKUP_IDS
    assert all(s.status == "nothing_found" for s in result.values())
    assert len(fake.users) == 3


def test_failed_call_is_no_answer() -> None:
    result, _ = _run(
        {
            "Introduction": None,
            "Limitations": {"answers": [_answer("A1", LIMITS, "States the limits.")]},
        }
    )
    assert result["A2"].status == "no_answer"
    assert result["A2"].reason == ""
    assert result["A1"].status == "found"


def test_unknown_and_malformed_answers_ignored() -> None:
    result, _ = _run(
        {
            "Limitations": {
                "answers": [
                    {"item_id": ["A1"], "quote": LIMITS},
                    _answer("Z9", LIMITS, "Not a question."),
                    _answer("B1", LIMITS, "Author item, not looked up."),
                    {"item_id": "A1"},
                    "A1",
                ]
            }
        }
    )
    assert "Z9" not in result and "B1" not in result
    assert result["A1"].status == "nothing_found"


def test_long_section_is_split() -> None:
    texts = [f"Paragraph {n} " + "word " * 80 for n in range(10)]
    ms = make_ms([("4", "Experiments", 4, texts), ("5", "Results", 6, ["Short."])])
    chunks = section_chunks(ms, context_tokens=250)
    experiments = [spans for title, spans in chunks if title == "Experiments"]
    assert len(experiments) > 1
    sent = [span for spans in experiments for span in spans]
    assert [s.text for s in sent] == texts
    assert [title for title, _ in chunks][-1] == "Results"
    order = [span.reading_order for _, spans in chunks for span in spans]
    assert order == sorted(order) == list(range(len(ms.spans)))


def test_short_sections_are_not_split() -> None:
    chunks = section_chunks(_ms(), context_tokens=6000)
    assert [(title, [s.text for s in spans]) for title, spans in chunks] == [
        ("Introduction", [INTRO]),
        ("Limitations", [LIMITS]),
        ("Ethics Statement", [RISKS]),
    ]


def test_reference_list_skipped() -> None:
    _, fake = _run({})
    assert fake.users
    assert not any(REFERENCE in user or "References" in user for user in fake.users)


def test_best_quote_wins() -> None:
    near = INTRO.replace(",", "")
    result, _ = _run(
        {
            "Introduction": {"answers": [_answer("A1", near, "Scope of the data.")]},
            "Limitations": {"answers": [_answer("A1", LIMITS, "States the limits.")]},
            "Ethics Statement": {"answers": [_answer("A2", RISKS, "Misuse.")]},
        }
    )
    a1 = result["A1"]
    assert a1.status == "found"
    assert [loc.quote for loc in a1.locations] == [LIMITS, INTRO]  # the paper's text
    assert a1.reason == "States the limits."
    assert a1.sections == ["Limitations", "Section 1"]

    result, _ = _run(
        {
            "Introduction": {"answers": [_answer("A1", near, "Scope.")]},
            "Limitations": {"answers": [_answer("A1", LIMITS, "Limits.")]},
            "Ethics Statement": {"answers": [_answer("A1", RISKS, "Also scope.")]},
        }
    )
    assert [loc.quote for loc in result["A1"].locations] == [LIMITS, RISKS]


def test_shown_passage_is_the_papers_sentence() -> None:
    before = "We collected the data over two years from public sources."
    after = "Future work will add more languages."
    ms = make_ms([("limitations", "Limitations", 9, [f"{before} {LIMITS} {after}"])])
    quote = LIMITS.replace(",", "")
    result, _ = _run({"Limitations": {"answers": [_answer("A1", quote)]}}, ms=ms)
    assert [loc.quote for loc in result["A1"].locations] == [LIMITS]


def _long_ms():
    texts = [f"Paragraph {n} " + "word " * 80 for n in range(10)]
    return make_ms([("4", "Experiments", 4, texts)])


def test_budget_leaves_room_for_prompt_and_answer() -> None:
    _, small = _run({}, ms=_long_ms(), context_tokens=2600)
    _, large = _run({}, ms=_long_ms(), context_tokens=20000)
    assert len(large.users) == 1
    assert len(small.users) > 1


def test_context_too_small_raises() -> None:
    with pytest.raises(ValueError, match="too small"):
        _run({}, ms=_long_ms(), context_tokens=2000)


def test_progress_per_chunk() -> None:
    messages: list[str] = []
    _run({}, progress=messages.append)
    assert messages == [
        "LLM reading section 1/3: Introduction",
        "LLM reading section 2/3: Limitations",
        "LLM reading section 3/3: Ethics Statement",
    ]


def test_shown_passage_for_a_clause_is_the_whole_sentence() -> None:
    sentence = (
        "We trained every model for three epochs on a single GPU, and the results "
        "of the smaller models were averaged over five random seeds to reduce variance."
    )
    ms = make_ms([("4", "Experiments", 4, [sentence])])
    clause = "the results of the smaller models were averaged over five random seeds"
    result, _ = _run({"Experiments": {"answers": [_answer("C2", clause)]}}, ms=ms)
    assert [loc.quote for loc in result["C2"].locations] == [sentence]


def test_shown_passage_does_not_bridge_to_similar_sentences() -> None:
    middle = "Annotators were paid above the minimum wage in their country."
    echo = "The study is limited to the settings above."
    ms = make_ms([("limitations", "Limitations", 9, [f"{LIMITS} {middle} {echo}"])])
    result, _ = _run({"Limitations": {"answers": [_answer("A1", LIMITS)]}}, ms=ms)
    assert [loc.quote for loc in result["A1"].locations] == [LIMITS]


def test_shown_passage_spanning_two_sentences() -> None:
    first = "We release the code under the MIT license."
    second = "The annotated data is released under CC BY 4.0 for research use."
    other = "Section 5 describes the experiments in more detail."
    ms = make_ms([("ethics", "Ethics Statement", 9, [f"{other} {first} {second}"])])
    quote = "under the MIT license. The annotated data is released under CC BY 4.0"
    result, _ = _run({"Ethics Statement": {"answers": [_answer("B2", quote)]}}, ms=ms)
    assert [loc.quote for loc in result["B2"].locations] == [f"{first} {second}"]


def test_quote_from_outside_the_chunk_not_grounded() -> None:
    # The reference list is never shown to the LLM, so it cannot verify a quote.
    result, _ = _run({"Introduction": {"answers": [_answer("B2", REFERENCE)]}})
    assert result["B2"].status == "not_grounded"


def test_quote_repeated_in_another_section_is_grounded_in_its_chunk() -> None:
    ms = make_ms(
        [
            ("abstract", "Abstract", 1, [LIMITS]),
            ("limitations", "Limitations", 9, [LIMITS]),
        ]
    )
    result, _ = _run({"Limitations": {"answers": [_answer("A1", LIMITS)]}}, ms=ms)
    a1 = result["A1"]
    assert a1.status == "found"
    assert a1.sections == ["Limitations"]
    assert [loc.page for loc in a1.locations] == [9]


def test_min_context_matches_the_too_small_error() -> None:
    least = min_context(FORM)
    _run({}, ms=_long_ms(), context_tokens=least)
    with pytest.raises(ValueError, match=f"above {least - 1} tokens"):
        _run({}, ms=_long_ms(), context_tokens=least - 1)


def test_prompt_says_to_quote_the_section_not_the_questions() -> None:
    from arrcheck.precheck.llm_suggest import _system_prompt

    prompt = _system_prompt([i for i in FORM.items if i.has_answer and i.lookup])
    assert "never from the questions or their guidance" in prompt
