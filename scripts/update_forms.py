"""Generate the bundled ARR checklist forms from openreview-py.

Fetches ``openreview/stages/arr_content.py`` at ``--ref``, reads the author
form (``responsible_nlp_checklist``) and the reviewer form
(``arr_reviewer_checklist``), compares each with the newest bundled form of
its kind and writes a new form file when anything changed. Author items whose
field and question are unchanged keep their cue; the others are listed as
needing one, and the cue test fails until a maintainer writes them.

Run: uv run python scripts/update_forms.py --version arr-YYYY-MM [--ref main]
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx

from arrcheck.precheck.form import (
    ChecklistForm,
    FormItem,
    FormSource,
    ReviewerForm,
    ReviewerItem,
)
from arrcheck.schemas import Answer

REPO = "openreview/openreview-py"
SOURCE_PATH = "openreview/stages/arr_content.py"
FORMS_DIR = Path(__file__).resolve().parents[1] / "src" / "arrcheck" / "precheck" / "forms"
AUTHOR_DICT = "responsible_nlp_checklist"
REVIEWER_DICT = "arr_reviewer_checklist"
# Yes/No questions whose justification is not named ``<question>_justification``.
_JUSTIFICATION_EXCEPTIONS = {
    "responsible_checklist": "potential_violation_justification",
    "need_ethics_review": "ethics_review_justification",
}

Form = ChecklistForm | ReviewerForm


def extract_dicts(source_text: str) -> tuple[dict, dict]:
    """The author and reviewer checklist dicts, read from the module source with ``ast``."""
    wanted = (AUTHOR_DICT, REVIEWER_DICT)
    nodes: dict[str, ast.expr] = {}
    for node in ast.parse(source_text).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    nodes[target.id] = node.value
    found = []
    for name in wanted:
        if name not in nodes:
            raise SystemExit(f"arr_content.py: {name} is missing")
        try:
            value = ast.literal_eval(nodes[name])
        except ValueError:
            value = None
        if not isinstance(value, dict):
            raise SystemExit(f"arr_content.py: {name} is not a literal dict")
        found.append(value)
    return found[0], found[1]


def _question(entry: dict) -> str:
    return entry["description"].split("\n", 1)[0].strip()


def _by_order(d: dict) -> list[tuple[str, dict]]:
    return sorted(d.items(), key=lambda pair: pair[1]["order"])


def build_author_form(d: dict, version: str, source: FormSource) -> ChecklistForm:
    """Author items: every non-elaboration field, in form order, with no cues yet."""
    questions = [(key, entry) for key, entry in _by_order(d) if not key.endswith("_elaboration")]
    ids = [key.split("_", 1)[0] for key, _ in questions]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"arr_content.py: {AUTHOR_DICT} reuses a letter ID: {', '.join(ids)}")
    items = [
        FormItem(
            item_id=item_id,
            field=key,
            parent=item_id[0] if item_id != item_id[0] and item_id[0] in ids else None,
            question=_question(entry),
            has_answer=True,
            answers=[Answer("NA" if a == "N/A" else a) for a in entry["value"]["param"]["enum"]],
            lookup=False,
            cue=None,
        )
        for item_id, (key, entry) in zip(ids, questions, strict=True)
    ]
    return ChecklistForm(version=version, kind="author", source=source, items=items)


def _justification(d: dict, key: str) -> str:
    candidates = [
        name
        for name in (f"{key}_justification", _JUSTIFICATION_EXCEPTIONS.get(key))
        if name is not None and name in d
    ]
    if not candidates:
        raise SystemExit(f"arr_content.py: no justification field for {key}")
    if len(candidates) > 1:
        raise SystemExit(
            f"arr_content.py: {key} has more than one justification field: {', '.join(candidates)}"
        )
    return candidates[0]


def build_reviewer_form(d: dict, version: str, source: FormSource) -> ReviewerForm:
    """Reviewer items: Yes/No questions with their justification fields, then free-text ones."""
    pairs = {
        key: _justification(d, key)
        for key, entry in d.items()
        if entry["value"]["param"].get("enum") == ["Yes", "No"]
    }
    justifications = set(pairs.values())
    items = [
        ReviewerItem(
            field=key,
            question=_question(entry),
            justification_field=pairs.get(key),
            default=d[pairs[key]]["value"]["param"].get("default") if key in pairs else None,
            order=entry["order"],
        )
        for key, entry in _by_order(d)
        if key not in justifications
    ]
    return ReviewerForm(version=version, kind="reviewer", source=source, items=items)


def _word_diff(old: str, new: str) -> str:
    old_words, new_words = old.split(), new.split()
    out: list[str] = []
    matcher = SequenceMatcher(None, old_words, new_words, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            out.extend(old_words[i1:i2])
            continue
        if i2 > i1:
            out.append("[-" + " ".join(old_words[i1:i2]) + "-]")
        if j2 > j1:
            out.append("{+" + " ".join(new_words[j1:j2]) + "+}")
    return " ".join(out)


def _compared(item: FormItem | ReviewerItem) -> dict[str, Any]:
    """Item attributes besides the question whose change is worth a new form."""
    if isinstance(item, FormItem):
        return {"answers": ", ".join(a.value for a in item.answers)}
    return {"justification_field": item.justification_field, "default": item.default}


def diff_forms(old: Form | None, new: Form) -> list[str]:
    """What changed from ``old`` to ``new``; empty when nothing did.

    Items are matched by ``field`` when both forms have fields, else by letter ID.
    """
    if old is None:
        return [f"added: {item.field}" for item in new.items]
    author = isinstance(new, ChecklistForm)
    by_field = all(item.field is not None for item in [*old.items, *new.items])

    def key(item: FormItem | ReviewerItem) -> str:
        return item.field if by_field else item.item_id  # type: ignore[return-value,union-attr]

    def label(item: FormItem | ReviewerItem) -> str:
        return f"{item.field} ({item.item_id})" if author and by_field else key(item)  # type: ignore[union-attr]

    olds = {key(item): item for item in old.items}
    news = {key(item): item for item in new.items}
    lines = [f"added: {label(item)}" for k, item in news.items() if k not in olds]
    lines += [f"removed: {label(item)}" for k, item in olds.items() if k not in news]
    for k, item in news.items():
        before = olds.get(k)
        if before is None:
            continue
        if before.question != item.question:
            lines.append(f"reworded: {label(item)}: {_word_diff(before.question, item.question)}")
        was, now = _compared(before), _compared(item)
        lines += [
            f"{name} changed: {label(item)}: {was[name]!r} -> {now[name]!r}"
            for name in now
            if was[name] != now[name]
        ]
    if author and by_field:
        old_fields = {item.item_id: item.field for item in old.items}  # type: ignore[union-attr]
        lines += [
            f"{item.item_id} now names {item.field} (was {old_fields[item.item_id]})"
            for item in new.items
            if item.item_id in old_fields and old_fields[item.item_id] != item.field
        ]
    return lines


def carry_cues(old: ChecklistForm | None, new: ChecklistForm) -> tuple[ChecklistForm, list[str]]:
    """Copy cues onto items whose field and question are unchanged; list the rest.
    With no ``old`` form every item needs a cue."""
    olds = old.items if old is not None else []
    known = {(item.field, item.question): item for item in olds if item.field is not None}
    items: list[FormItem] = []
    needs: list[str] = []
    for item in new.items:
        match = known.get((item.field, item.question))
        if match is not None and match.cue is not None:
            items.append(item.model_copy(update={"cue": match.cue, "lookup": match.lookup}))
        else:
            items.append(item.model_copy(update={"cue": None, "lookup": False}))
            needs.append(item.item_id)
    return new.model_copy(update={"items": items}), needs


def _newest_bundled(kind: str) -> Form | None:
    """The bundled form of ``kind`` with the newest commit date (``arr-2026`` if none has one)."""
    model = ChecklistForm if kind == "author" else ReviewerForm
    forms = [
        model.model_validate_json(text)
        for path in sorted(FORMS_DIR.glob("*.json"))
        if json.loads(text := path.read_text(encoding="utf-8")).get("kind") == kind
    ]
    sourced = [form for form in forms if form.source is not None]
    if sourced:
        return max(sourced, key=lambda form: form.source.commit_date)
    return next((form for form in forms if form.version == "arr-2026"), None)


def _fetch(ref: str) -> tuple[str, FormSource]:
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        response = client.get(
            f"https://api.github.com/repos/{REPO}/commits",
            params={"path": SOURCE_PATH, "sha": ref, "per_page": 1},
            headers=headers,
        )
        response.raise_for_status()
        commits = response.json()
        if not commits:
            raise SystemExit(f"{REPO}: no commit touches {SOURCE_PATH} at {ref}")
        sha = commits[0]["sha"]
        response = client.get(f"https://raw.githubusercontent.com/{REPO}/{sha}/{SOURCE_PATH}")
        response.raise_for_status()
    source = FormSource(
        repo=REPO,
        path=SOURCE_PATH,
        commit=sha,
        commit_date=commits[0]["commit"]["committer"]["date"],
    )
    return response.text, source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="main", help="openreview-py git ref (default: main)")
    parser.add_argument("--version", required=True, help="author form version, e.g. arr-2026-10")
    parser.add_argument("--force", action="store_true", help="overwrite a form file that already exists")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.version.startswith("arr-"):
        parser.error("--version must start with 'arr-'")
    text, source = _fetch(args.ref)
    author_dict, reviewer_dict = extract_dicts(text)
    reviewer_version = "arr-reviewer-" + args.version.removeprefix("arr-")
    print(f"{REPO} {SOURCE_PATH} at {source.commit} ({source.commit_date})")
    writes: list[tuple[Path, Form]] = []
    for kind, new in (
        ("author", build_author_form(author_dict, args.version, source)),
        ("reviewer", build_reviewer_form(reviewer_dict, reviewer_version, source)),
    ):
        old = _newest_bundled(kind)
        print(f"\n{kind} form {new.version} against {old.version if old else 'nothing'}:")
        changes = diff_forms(old, new)
        if not changes:
            print("  no changes; nothing written")
            continue
        for line in changes:
            print(f"  {line}")
        if isinstance(new, ChecklistForm):
            new, needs = carry_cues(old, new)  # type: ignore[arg-type]
            if needs:
                print(f"  needs a cue: {', '.join(needs)}")
        writes.append((FORMS_DIR / f"{new.version}.json", new))
    existing = [path.name for path, _ in writes if path.exists()]
    if existing and not args.force:
        raise SystemExit(f"{', '.join(existing)} already exist(s) in {FORMS_DIR}; pass --force to overwrite")
    for path, form in writes:
        path.write_text(form.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
