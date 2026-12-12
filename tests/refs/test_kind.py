"""Tests for telling web pages, models and software from papers."""

from __future__ import annotations

import pytest

from arrcheck.refs.bibtex import parse_bib
from arrcheck.refs.kind import cited_link, cited_links, non_paper_reason
from arrcheck.refs.model import CitedRef


def _pdf(raw: str, authors: list[str], venue: str = "") -> CitedRef:
    return CitedRef(key="pdf:1", origin="pdf", raw=raw, authors=authors, venue=venue, title="T")


@pytest.mark.parametrize(
    ("ref", "reason"),
    [
        # A model page, its URL broken across lines.
        (
            _pdf(
                "Anthropic. 2025a. Claude-4.1-Opus: A large lan- guage model. "
                "https://www.anthropic.com/ news/claude-opus-4-1. Accessed: January 2026.",
                ["Anthropic"],
                "https://www.anthropic.com/ news/claude-opus-4-1. Accessed: January 2026.",
            ),
            "links to https://www.anthropic.com/news/claude-opus-4-1",
        ),
        # No link, but an access date.
        (
            _pdf(
                "Qwen Team. 2025a. Qwen3-235B-A22B: A large language model. Accessed: January 2026.",
                ["Qwen Team"],
                "Accessed: January 2026.",
            ),
            "gives an access date",
        ),
        # A Notion page.
        (
            _pdf("Michael Luo and Ion Stoica. 2025. Deepscaler. Notion page.", ["Michael Luo", "Ion Stoica"], "Notion page."),
            "published on a notion",
        ),
        # Only an organisation as author, no venue, and a link.
        (
            _pdf("Qwen Team. 2024. Qwq: Reflect deeply. https://qwenlm.github.io/blog/qwq.", ["Qwen Team"]),
            "links to https://qwenlm.github.io/blog/qwq",
        ),
    ],
)
def test_non_paper_reasons(ref: CitedRef, reason: str) -> None:
    assert non_paper_reason(ref) == reason


@pytest.mark.parametrize(
    "ref",
    [
        _pdf(
            "Ann Lee. 2024. A title. arXiv preprint. https://arxiv.org/abs/2401.00001.",
            ["Ann Lee"],
            "arXiv preprint.",
        ),
        _pdf(
            "Ann Lee. 2020. A title. In Proc. of ACL. https://aclanthology.org/ 2020.acl-main.1.",
            ["Ann Lee"],
            "In Proc. of ACL.",
        ),
        # A company report published at a venue is a paper.
        _pdf("OpenAI. 2023. GPT-4 technical report. arXiv preprint.", ["OpenAI"], "arXiv preprint."),
        # Books and papers by people without a venue are still looked up.
        _pdf("George E Andrews. 2004. Integer partitions. Cambridge University Press.", ["George E Andrews"], "Cambridge University Press."),
        _pdf("Ann Lee. 2024. A title.", ["Ann Lee"]),
        # Only organisations and no venue is how made-up company reports look:
        # without a link or access date they are looked up as papers.
        _pdf("OpenAI. 2023. Recursive self-improvement via latent distillation.", ["OpenAI"]),
        _pdf("OpenAI. 2024. Learning to reason with llms.", ["OpenAI"]),
        # A link to a paper host is no web-page signal either.
        _pdf("Google. 2024. A title. https://openreview.net/forum?id=abc.", ["Google"]),
    ],
)
def test_papers_are_not_flagged(ref: CitedRef) -> None:
    assert non_paper_reason(ref) is None


def _bib(raw: str, venue: str = "", **kw: str) -> CitedRef:
    """A .bib entry checked without a PDF (not paired: no ``pdf_raw``), parsed as `read_bib` does."""
    (ref,) = parse_bib(raw)
    assert ref.venue == venue
    return ref.model_copy(update=kw)


@pytest.mark.parametrize(
    ("ref", "reason"),
    [
        (_bib("@misc{x, title={Qwen3}, url={https://github.com/QwenLM/Qwen3}}"),
         "links to https://github.com/QwenLM/Qwen3"),
        (_bib(r"@misc{x, title={Llama}, howpublished={\url{https://huggingface.co/meta-llama/Llama-3.1-8B}}}"),
         "links to https://huggingface.co/meta-llama/Llama-3.1-8B"),
        (_bib("@misc{x, title={Claude}, note={Accessed: 2025-05-01}}"), "gives an access date"),
        (_bib("@online{x, title={Claude}, urldate={2025-05-01}}"), "gives an access date"),
        (_bib("@misc{x, title={DeepScaleR}, howpublished={Notion Blog}}", venue="Notion Blog"),
         "published on a notion"),
        # A paper's entry type with a venue naming a blog: authors file blog posts as @article.
        (_bib("@article{x, title={Gemini}, journal={Google DeepMind Blog}, url={https://deepmind.google/g}}",
              venue="Google DeepMind Blog"),
         "links to https://deepmind.google/g"),
        # A technical report without a venue may be a company page.
        (_bib("@techreport{x, title={T}, institution={Acme}, url={https://acme.ai/report}}"),
         "links to https://acme.ai/report"),
    ],
)
def test_bib_entries_without_a_pdf_are_judged_by_their_fields(ref: CitedRef, reason: str) -> None:
    assert non_paper_reason(ref) == reason


@pytest.mark.parametrize(
    "ref",
    [
        # A link to a host that publishes papers.
        _bib("@inproceedings{x, title={T}, url={https://aclanthology.org/2024.acl-long.1}}"),
        # An identifier or a paper venue is looked up, whatever else the entry links to.
        _bib("@misc{x, title={T}, url={https://github.com/a/b}}", doi="10.18653/v1/x"),
        _bib("@misc{x, title={T}, url={https://github.com/a/b}}", arxiv_id="2401.99999"),
        _bib("@inproceedings{x, title={T}, booktitle={Proceedings of ACL}, url={https://github.com/a/b}}",
             venue="Proceedings of ACL"),
        # "Accessed" as a title word is not an access date.
        _bib("@article{x, title={Accessed and unaccessed memories}, journal={Memory}}", venue="Memory"),
        # A paper's entry type or a BibTeX venue that does not start with "Proceedings":
        # a made-up paper does not escape the lookup through a working link.
        _bib("@inproceedings{x, title={Zorblat}, booktitle={Findings of the Association for "
             "Computational Linguistics: ACL 2024}, url={https://github.com/lee/zorblat}}",
             venue="Findings of the Association for Computational Linguistics: ACL 2024"),
        _bib("@inproceedings{x, title={T}, url={https://github.com/a/b}}"),
        _bib("@misc{x, title={T}, journal={The Straits Times}, url={https://straitstimes.com/a}}",
             venue="The Straits Times"),
        # Zotero's urldate next to a link to a paper host, or on a paper's entry type.
        _bib("@misc{x, title={T}, url={https://openreview.net/forum?id=abc}, urldate={2025-05-01}}"),
        _bib("@inproceedings{x, title={T}, url={https://example.org/t.pdf}, urldate={2025-05-01}}"),
        # "Retrieved from" in an abstract or title is not an access date.
        _bib("@misc{x, title={T}, abstract={Passages retrieved from Wikipedia}}"),
        # A PDF entry with no text is not judged on anything.
        CitedRef(key="pdf:1", origin="pdf", raw="", title="T"),
    ],
)
def test_bib_papers_without_a_pdf_are_not_flagged(ref: CitedRef) -> None:
    assert non_paper_reason(ref) is None


@pytest.mark.parametrize(
    "ref",
    [
        # "Retrieved" as a title word is not an access date.
        _pdf(
            "Ann Lee. 2024. Retrieved context improves factual consistency.",
            ["Ann Lee"],
        ),
        _pdf("Ann Lee. 2024. Accessed and unaccessed memories.", ["Ann Lee"]),
        # An identifier is looked up, whatever else the entry links to.
        _pdf(
            "Ann Lee. 2024. A title. arXiv:2401.99999. https://github.com/lee/repo.",
            ["Ann Lee"],
        ).model_copy(update={"arxiv_id": "2401.99999"}),
        _pdf(
            "Ann Lee. 2024. A title. doi:10.1234/x. https://github.com/lee/repo.",
            ["Ann Lee"],
        ).model_copy(update={"doi": "10.1234/x"}),
        # A proceedings or journal venue makes it a paper despite a link.
        _pdf(
            "Ann Lee. 2024. A title. In Findings of ACL. https://github.com/lee/repo.",
            ["Ann Lee"],
            "In Findings of ACL. https://github.com/lee/repo.",
        ),
        _pdf(
            "Ann Lee. 2024. A title. Proceedings of the Web Conference. Accessed: 2024.",
            ["Ann Lee"],
            "Proceedings of the Web Conference.",
        ),
        _pdf(
            "Ann Lee. 2024. A title. Journal of Blog Studies, 3(2). https://lee.io/x.",
            ["Ann Lee"],
            "Journal of Blog Studies, 3(2).",
        ),
        _pdf(
            "Ann Lee. 2024. A title. Transactions on GitHub Mining. https://lee.io/x.",
            ["Ann Lee"],
            "Transactions on GitHub Mining.",
        ),
    ],
)
def test_guards_keep_papers(ref: CitedRef) -> None:
    assert non_paper_reason(ref) is None


@pytest.mark.parametrize(
    "raw",
    [
        "Meta. 2024. Llama 3 model card. Accessed: 2024-05-01.",
        "Meta. 2024. Llama 3 model card. Accessed 12 May 2024.",
        "Meta. 2024. Llama 3 model card. Accessed on March 3, 2024.",
        "Meta. 2024. Llama 3 model card. Retrieved from the Meta site.",
        "Meta. 2024. Llama 3 model card. Retrieved on 2024-05-01.",
        "Meta. 2024. Llama 3 model card. Last visited: June 2024.",
    ],
)
def test_access_date_forms(raw: str) -> None:
    assert non_paper_reason(_pdf(raw, ["Ann Lee"])) == "gives an access date"


@pytest.mark.parametrize(
    "url",
    [
        "https://pubmed.ncbi.nlm.nih.gov/31234567/",
        "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1234567/",
        "https://hal.science/hal-01234567",
        "https://eprint.iacr.org/2020/123",
        "https://zenodo.org/records/1234567",
        "https://www.researchgate.net/publication/123_A_title",
        "https://dblp.org/rec/conf/acl/Lee20",
        "https://osf.io/abcde",
        "https://escholarship.org/uc/item/1x2y3z",
        "https://link.springer.com/chapter/10.1007/x",
        "https://openaccess.thecvf.com/content/CVPR2024/papers/x.pdf",
    ],
)
def test_scholarly_hosts_are_papers(url: str) -> None:
    assert non_paper_reason(_pdf(f"Ann Lee. 2024. A title. {url}.", ["Ann Lee"])) is None


def test_scholarly_names_in_a_path_do_not_count() -> None:
    raw = "Ann Lee. 2024. A title. https://github.com/lee/springer-arxiv-tools."
    reason = non_paper_reason(_pdf(raw, ["Ann Lee"]))
    assert reason == "links to https://github.com/lee/springer-arxiv-tools"


def test_text_that_is_not_a_link_is_ignored() -> None:
    raw = "Ann Lee. 2024. A title. https://lee[lab.io/x."
    assert non_paper_reason(_pdf(raw, ["Ann Lee"])) is None


def test_bib_entries_are_judged_by_their_pdf_text() -> None:
    ref = CitedRef(
        key="x",
        origin="bib",
        raw="@misc{x, url={https://example.com}}",
        title="T",
        pdf_raw="Meta. 2024. Llama 3 model card. Accessed: 2024-05-01.",
    )
    assert non_paper_reason(ref) == "gives an access date"


@pytest.mark.parametrize(
    ("printed", "url"),
    [
        # Links broken after a "/" with a space, and wrapped in brackets or
        # followed by sentence punctuation.
        (
            "https://github.com/jdoe/ detect-pretrain-code-contamination.",
            "https://github.com/jdoe/detect-pretrain-code-contamination",
        ),
        ("https: //huggingface.co/datasets/jdoe/ amc23.", "https://huggingface.co/datasets/jdoe/amc23"),
        (
            "https://www.example.org/files/ the-study-guide.pdf.",
            "https://www.example.org/files/the-study-guide.pdf",
        ),
        ("(https://qwenlm.github.io/blog/qwq-32b/).", "https://qwenlm.github.io/blog/qwq-32b/"),
        ("<https://github.com/foo/bar>", "https://github.com/foo/bar"),
        ("\u201chttps://github.com/foo/bar\u201d,", "https://github.com/foo/bar"),
        ("https://github.com/foo/detect- pretrain.", "https://github.com/foo/detect-pretrain"),
        ("https://github.com/foo/my_ repo.", "https://github.com/foo/my_repo"),
        # Balanced brackets belong to the link.
        ("https://en.wikipedia.org/wiki/Foo_(bar).", "https://en.wikipedia.org/wiki/Foo_(bar)"),
        # Dates, access notes and next words are not continuations.
        ("https://example.com/ 2024-05-01.", "https://example.com/"),
        ("https://example.com/ 2024.", "https://example.com/"),
        ("https://example.com/ Accessed: 2024-05-01.", "https://example.com/"),
        ("https://example.com/ accessed 2024.", "https://example.com/"),
        ("https://example.com/ Blog post.", "https://example.com/"),
        # A one-label host cut after its dot takes the rest of the domain.
        ("https://suno. com.", "https://suno.com"),
        ("https://www.suno. com/song/1.", "https://www.suno.com/song/1"),
        # So does a host of several labels, when a common top-level domain follows.
        ("https://assets.anthropic. com/m/12f/card.pdf.", "https://assets.anthropic.com/m/12f/card.pdf"),
        ("https://blog.tavily. com/research-en/.", "https://blog.tavily.com/research-en/"),
        ("https://example.com. and more.", "https://example.com"),
        ("https://example.com/. news/post/", "https://example.com/"),
        ("https://example.com/a, more/text/", "https://example.com/a"),
        # Venues, acronyms, numbers and abbreviations start the next field.
        ("https://example.com/ ACL.", "https://example.com/"),
        ("https://example.com/ NeurIPS/ICML.", "https://example.com/"),
        ("https://example.com/ arXiv preprint.", "https://example.com/"),
        ("https://example.com/ 12.", "https://example.com/"),
        ("https://example.com/ pp. 1-9.", "https://example.com/"),
        ("https://example.com/ et al.", "https://example.com/"),
        ("https://example.com/ pdf.", "https://example.com/"),
    ],
)
def test_printed_links(printed: str, url: str) -> None:
    assert cited_link(_pdf(f"Ann Lee. 2024. A title. {printed} More text.", ["Ann Lee"])) == url


@pytest.mark.parametrize(
    "field",
    ["url = {https://github.com/jdoe/detect\\_pretrain}", "howpublished = {\\url{https://github.com/jdoe/detect\\_pretrain}}"],
)
def test_bib_entries_open_their_bib_link(field: str) -> None:
    (ref,) = parse_bib(f"@misc{{x, title={{T}}, {field}}}")
    ref = ref.model_copy(update={"pdf_raw": "Ann Lee. 2024. T. https://github.com/jdoe/ detect pretrain."})
    assert cited_link(ref) == "https://github.com/jdoe/detect_pretrain"
    assert non_paper_reason(ref) == "links to https://github.com/jdoe/detect_pretrain"


@pytest.mark.parametrize(
    ("printed", "urls"),
    [
        (
            "https://github.com/jdoe/ detect-pretrain.",
            ["https://github.com/jdoe/detect-pretrain", "https://github.com/jdoe/"],
        ),
        ("https://example.com/ GPT-4o model.", ["https://example.com/", "https://example.com/GPT-4o"]),
        ("https://suno. com.", ["https://suno.com"]),
        ("https://example.com/moe.", ["https://example.com/moe"]),
    ],
)
def test_broken_links_also_read_the_other_way(printed: str, urls: list[str]) -> None:
    assert cited_links(_pdf(f"Ann Lee. 2024. A title. {printed} More text.", ["Ann Lee"])) == urls


def test_bib_fields_given_by_string_macros() -> None:
    # A macro venue is a venue: a paper filed as @misc does not become a web page.
    (paper,) = parse_bib('@string{c = "Findings of ACL"}\n'
                         "@misc{x, title={Zorblat}, booktitle=c, url={https://github.com/lee/zorblat}}")
    assert non_paper_reason(paper) is None
    # A macro link is a link.
    (page,) = parse_bib('@string{hf = "https://huggingface.co/m/x"}\n@misc{x, title={X}, url=hf}')
    assert non_paper_reason(page) == "links to https://huggingface.co/m/x"


def test_bib_link_without_scheme() -> None:
    (ref,) = parse_bib("@online{x, title={X}, url={www.example.com/x}}")
    assert cited_link(ref) == "https://www.example.com/x"


def test_bib_ref_keeps_its_fields_through_json() -> None:
    # A reference saved as JSON and loaded again is judged the same.
    (ref,) = parse_bib("@misc{x, title={T}, url={https://github.com/lee/z}}")
    reloaded = CitedRef.model_validate_json(ref.model_dump_json())
    assert non_paper_reason(reloaded) == "links to https://github.com/lee/z"
