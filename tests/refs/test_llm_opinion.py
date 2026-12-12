from __future__ import annotations

from arrcheck.refs.llm_opinion import WARNING_STATUSES, add_opinions, opinion_prompt
from arrcheck.refs.model import (
    CitedRef,
    DiffStatus,
    FieldDiff,
    LLMOpinion,
    ReferenceResult,
    RefStatus,
    SourceRecord,
)


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def chat_json(self, system, user, max_tokens=1024, require=None):
        self.calls.append((system, user))
        return self.reply


def _result(status: RefStatus, **kw) -> ReferenceResult:
    ref = CitedRef(key="k", origin="bib", title="Attention", raw="Vaswani. Attention. 2017.")
    return ReferenceResult(ref=ref, status=status, **kw)


def _rows() -> list[ReferenceResult]:
    return [
        _result(RefStatus.MATCH),
        _result(RefStatus.PARTIAL_MAJOR),
        _result(RefStatus.PARTIAL_MINOR),
        _result(RefStatus.NOT_FOUND),
    ]


def test_warning_statuses():
    assert WARNING_STATUSES == {RefStatus.PARTIAL_MAJOR, RefStatus.NOT_FOUND}


def test_only_warnings_get_opinions():
    fake = FakeLLM({"label": "likely_real", "explanation": "x"})
    out = add_opinions(_rows(), fake)
    assert out[0].llm_opinion is None
    assert out[2].llm_opinion is None
    assert out[1].llm_opinion is not None and out[3].llm_opinion is not None
    assert len(fake.calls) == 2


def test_label_and_explanation():
    reply = {"label": "likely_harmless", "explanation": "Same paper, author name spelled differently."}
    out = add_opinions([_result(RefStatus.NOT_FOUND)], FakeLLM(reply))
    assert out[0].llm_opinion == LLMOpinion(
        label="likely_harmless", explanation="Same paper, author name spelled differently."
    )


def test_bad_label_is_no_answer():
    for reply in ({"label": "maybe", "explanation": "hm"}, None, ["likely_real"]):
        out = add_opinions([_result(RefStatus.NOT_FOUND)], FakeLLM(reply))
        assert out[0].llm_opinion == LLMOpinion(label=None, explanation="")


def test_prompt_contents():
    bib = "@inproceedings{k, title = {T}, year = {2017}}"
    printed = "As printed: Vaswani et al. 2017"
    ref = CitedRef(key="k", origin="bib", title="T", raw=bib, pdf_raw=printed)
    rec = SourceRecord(
        source="dblp", identifier="id1", title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer"], year=2018, venue="NeurIPS",
    )
    res = ReferenceResult(
        ref=ref, status=RefStatus.PARTIAL_MAJOR, versions=[rec],
        diffs=[FieldDiff(field="year", status=DiffStatus.major, cited="2017", found="2018",
                         note="year off by one")],
        note="overall note here",
    )
    p = opinion_prompt(res)
    assert f"BibTeX entry:\n{bib}" in p
    assert f"Printed in the paper:\n{printed}" in p
    for s in ("Attention Is All You Need", "Ashish Vaswani", "Noam Shazeer", "year: 2018",
              "NeurIPS", "dblp", "overall note here", "year off by one"):
        assert s in p

    unpaired = opinion_prompt(res.model_copy(update={"ref": ref.model_copy(update={"pdf_raw": ""})}))
    assert f"BibTeX entry:\n{bib}" in unpaired
    assert "Printed in the paper" not in unpaired

    pdf_ref = CitedRef(key="p", origin="pdf", title="T", raw=printed)
    from_pdf = opinion_prompt(res.model_copy(update={"ref": pdf_ref}))
    assert f"Citation as written:\n{printed}" in from_pdf
    assert "BibTeX entry" not in from_pdf

    closest = rec.model_copy(update={"source": "crossref", "title": "Closest Title"})
    res2 = _result(RefStatus.NOT_FOUND, closest=closest)
    p2 = opinion_prompt(res2)
    assert "Vaswani. Attention. 2017." in p2
    assert "Closest Title" in p2 and "crossref" in p2


def test_warning_never_removed():
    rows = _rows()
    out = add_opinions(rows, FakeLLM(None))
    assert len(out) == len(rows)
    assert [r.status for r in out] == [r.status for r in rows]
    assert all(r.llm_opinion is None for r in rows)  # inputs not mutated
