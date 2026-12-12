<p align="center">
  <img src="docs/brand/paper-owl.png" width="128" height="128" alt="">
</p>

<h1 align="center">CheckARR</h1>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/License-AGPL--3.0-blue.svg"></a>
  <img alt="Python 3.12 | 3.13" src="https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg">
  <a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/badge/uv-package%20manager-DE5FE9?logo=uv"></a>
  <a href="https://github.com/checkarr-dev/checkarr/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/checkarr-dev/checkarr/actions/workflows/ci.yml/badge.svg"></a>
</p>

<p align="center">
  <em>Check your ACL Rolling Review paper against the rules and your checklist before you submit</em>
</p>

CheckARR checks a paper for ACL Rolling Review (ARR) before you submit it.
It reads the PDF on your own machine and writes an HTML report with two
parts:

- **Desk-reject checks.** Problems that the ARR call for papers names as
  reasons to reject a paper without review: a missing or misplaced
  Limitations section, a main text past the page limit, author names or
  personal links that break anonymity, hidden instructions to reviewers or
  language models, leftover `TODO` markers and `??` references, and more.
  Each finding is marked BLOCKING, CHECK, OK or NOT CHECKED and points to
  the place on the page.
- **Checklist suggestions.** For the Responsible NLP checklist questions
  that need a section number or a detail that is easy to leave out,
  CheckARR suggests "Yes" with the passage it found, or says that it found
  nothing. You still answer the checklist on OpenReview.

By default nothing is uploaded and no language model is used.

**Walkthrough video:** [checkarr-dev.github.io/walkthrough.mp4](https://checkarr-dev.github.io/walkthrough.mp4)

**Example reports:** [`gallery/`](gallery/) holds reports on ACL 2026 papers.

## Install and run

CheckARR needs Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uvx --from git+https://github.com/checkarr-dev/checkarr checkarr paper.pdf --authors "Jane Doe, Li Wei"
```

The command prints a one-line summary, writes `paper.checkarr.html` next
to the PDF and opens it. Useful options:

| Option | Effect |
|---|---|
| `--authors "A, B"` | names to look for in the PDF; without them the name check is skipped |
| `--short` | short paper: 4-page limit instead of 8 |
| `--page-limit N` | any other page limit |
| `--checklist FILE` | checklist answers you already wrote (`.json` or an ACL Anthology `.checklist.pdf`); turns on the checklist form checks against the form the file names |
| `--form VERSION` | checklist form to check against, overriding the one the file names (`arr-2026-10`, the live ARR form, `arr-2026` or `acl-2026-subset`) |
| `--check-refs` | verify cited references online (opt-in; sends titles, IDs and links as described below) |
| `--bib FILE` | BibTeX file with the cited references (used with `--check-refs`) |
| `--llm URL` | use a local LLM server (see "Local LLM (optional)" below) |
| `--llm-model NAME` | model on that server (needed if it serves several) |
| `--llm-context N` | context window of the LLM server's model, in tokens (default 6000) |
| `--no-open` | do not open the browser |
| `--for reviewer` | reviewer view: what CheckARR found for each reviewer checklist question (see below) |
| `--json` | print the report as JSON |

A `.json` answers file names its form at the top and keys each answer by
item:

```json
{
  "form": "arr-2026-10",
  "A1": {"answer": "yes", "section": "Section 7"},
  "B": {"answer": "no", "justification": "We use no artifacts."}
}
```

The answer is `yes`, `no` or `n/a`. A file without `"form"` is refused;
files written for the earlier 2026 ARR form need `"form": "arr-2026"`.
Without `--checklist`, suggestions follow the live ARR form.

The exit code is 2 if there is a BLOCKING finding, 1 if the tool fails and
0 otherwise, so `checkarr paper.pdf --no-open` can run in a build script
or CI job.

### Web page

```sh
uvx --from "checkarr[ui] @ git+https://github.com/checkarr-dev/checkarr" checkarr serve
```

This opens a page on `127.0.0.1:8765`. Drop the PDF on it to get the same
report. The page listens only on your own machine, and uploaded files are
deleted after each check.

Reference verification is off by default here too. Tick "Verify
references online" to turn it on (the same as `--check-refs`, which sends
the data described below), and optionally upload the paper's `.bib` file
(the same as `--bib`). A `.bib` file without the box ticked is refused.

## For reviewers

```sh
uvx --from git+https://github.com/checkarr-dev/checkarr checkarr paper.pdf --for reviewer
```

With `--for reviewer` (or "I am a reviewer" on the web page), the report
follows the ARR reviewer checklist on OpenReview. For each question it
says what CheckARR checked and shows what it found: Problem found, No
problem found, Not checked, or Your judgment when the PDF cannot answer
the question. It points to the place on the page where it can.

CheckARR never answers a question Yes or No for you. You answer each
question on OpenReview. The exit code is 0 whatever CheckARR finds, and 1
only when the run itself fails (for example an unreadable PDF).

Nothing is sent anywhere by default. With `--check-refs` the references
are looked up as described below, but links in the references are not
opened.

## Checking references (`--check-refs`)

`checkarr paper.pdf --check-refs [--bib refs.bib]` looks up each reference in
the paper's reference list and compares the title, authors, venue and year
with what it finds. References that are missing or differ in authors or title
are listed as findings to check. References that differ only in venue or year
are shown in the references table but do not get a finding.

Without a PDF, `checkarr --check-refs --bib refs.bib` checks every entry of the
BibTeX file, cited or not, and writes the same report (`refs.checkarr.html`,
or JSON with `--json`). `--bib` can be given more than once. Files with more
than 5,000 entries together (the full ACL Anthology export) are refused: pass
only the entries you cite. With a PDF, only the `.bib` entries that pair with
the PDF's reference list are checked.

This option is off by default because it sends data over the internet. For
each reference it may contact:

- Semantic Scholar, Crossref and arXiv, to look up DOIs and arXiv IDs,
- Semantic Scholar and DBLP, to search by title,
- Crossref and arXiv, to search by title when the others find nothing,
- DBLP's SPARQL endpoint, to look up the other names a record's authors
  publish under, when a cited author is not in the record found.
- the web site a reference links to, when the reference cites a web page,
  model or software that no service finds: the link is opened to check that
  the page exists and mentions the cited title. A dead link, or a page that
  does not mention the title, is reported as not found, and so is a web
  reference without a link to open (only an access date, or a blog or
  repository named as its venue). A link that cannot be checked (the site
  refuses the request, needs JavaScript, serves a download or a page too
  large to read) is listed as a finding to check by hand.

It sends each reference's title and its DOI or arXiv ID. In addition:

- DBLP's search gets the first author's surname with the title when the
  title alone is ambiguous.
- arXiv gets the first author's surname and up to four words of the title
  for each reference no service finds, to find a paper retitled after the
  version cited.
- DBLP's SPARQL endpoint gets the titles when DBLP's search blocks the
  tool (no surname), and the title of the record found for the name lookup.
- The site a web-page, model or software reference links to gets a request
  for that link, when no service finds the reference. If the site redirects,
  the site it redirects to gets a request too (at most 5 redirects).

It does not send the paper itself. Every service and every site a reference
links to sees your IP address, as with any web request. The report lists
every query sent, including each link opened.

DBLP may be unavailable: it currently blocks many automated requests. The
check still runs without it. A reference that no service finds while a
service failed is marked as not verified instead of not found.

Optional environment variables:

- `CHECKARR_MAILTO`: your email address. It is added to the User-Agent of
  every request to the services above (not to the sites references link
  to) and lets Crossref put you in its "polite" pool.
- `S2_API_KEY`: a Semantic Scholar API key, for a higher rate limit.
- `CHECKARR_CACHE_DIR`: where responses are cached (default
  `~/.cache/checkarr/refs`). Cached entries expire after 30 days, dead links
  after 7 days.

## Updating the checklist forms

The checklist forms are bundled in `src/arrcheck/precheck/forms/`. They
are generated from `openreview/stages/arr_content.py` in openreview-py.
When ARR changes a form, run:

```sh
uv run python scripts/update_forms.py --ref <commit> --version arr-YYYY-MM
```

The script writes a new form file when a question changed and lists the
author items that need a new cue. Cue entries live in
`src/arrcheck/precheck/suggest_items.json`; the new form file only holds
each item's `cue` key (the name of an entry in that file) and `lookup`.
Add any missing entries to `suggest_items.json`, set `cue` and `lookup`
for each listed item in the new form file, run `uv run pytest -q` (the
cue test fails until every cue is set), then release a new version.

## Local LLM (optional)

With `--llm URL`, CheckARR also asks an LLM that you run yourself. It reads
the paper section by section and quotes the passages that answer the
checklist questions, shown above the keyword-search passage and labelled
"LLM". A quote is shown only if it is found in the paper. With
`--check-refs` it also gives an opinion ("likely real" or "likely
harmless") next to each citation warning; the warning stays in the report.
The LLM never answers the checklist for you.

Any server with an OpenAI-style API works (Ollama, LM Studio, llama.cpp).
With [Ollama](https://ollama.com):

```sh
ollama pull qwen3:8b
checkarr paper.pdf --llm http://localhost:11434/v1 --llm-model qwen3:8b
```

The server must be on your machine or your private network; other
addresses are refused. With a private-network address (another computer
on your LAN), the paper's text leaves your laptop but not your local
network. If the server cannot be reached or does not serve the model, the
check stops before it starts. A call that fails is shown as "LLM did not
answer", and the report header gives the model, the server and the number
of failed calls. Replies are cached in the `llm` folder of the cache
directory (`CHECKARR_CACHE_DIR`).

`--llm-context` is the model's context window as the server sets it. Each
call sends the instructions (about 1,400 tokens with the default form), a
part of a section, and room for an answer of up to 1,024 tokens, so the
default of 6000 leaves about 3,600 tokens for the paper's text. Ollama's
default window is smaller and it silently cuts longer prompts, so raise it
on both sides:

```sh
OLLAMA_CONTEXT_LENGTH=8192 ollama serve
checkarr paper.pdf --llm http://localhost:11434/v1 --llm-model qwen3:8b --llm-context 8192
```

A model tag such as `qwen3:8b` names whatever weights the server has under
that name; it is not a fixed version, so the same tag can give different
suggestions after an update.

The web page has the same two fields, "Local LLM server" and "LLM model".

## License

CheckARR is released under the GNU Affero General Public License v3.0 or
later (see `LICENSE`). It reads PDFs with
[PyMuPDF](https://github.com/pymupdf/PyMuPDF), which is licensed under the
AGPL-3.0.

The checklist form text comes from
[openreview-py](https://github.com/openreview/openreview-py), which is
licensed under the MIT License.
