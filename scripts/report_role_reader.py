"""Compare individual role questions with the earlier type-first readings."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.report_clause_reader import VARIANTS, _citations, _ratio, _study
from scripts.report_public_interpretation import STYLE, _detail, _name, _table
from scripts.score_prose_reader import metrics


def _read(root: Path, *, replay: bool = False) -> tuple[dict, dict, str]:
    """Use the paired evidence review and, for the baseline, its duplicate replay."""
    frozen, scores = _study(root)
    audit = sealed_read(root / "citations.json")
    if (
        audit["readings"] != frozen["artifact_sha256"]
        or audit["tasks"].keys() != scores.keys()
    ):
        raise ValueError("Citation audit belongs to different readings")
    rows = {}
    for key, raw in scores.items():
        score = raw | (raw.get("replay", {}) if replay else {})
        cited = audit["tasks"][key]["cited"]
        missing = [field for field, hit in cited.items() if not hit]
        rows[key] = score | {
            "uncited": missing,
            "supported": score["expanded_exact"] and bool(cited) and not missing,
        }
    return frozen["tasks"], rows, audit["reference"]


def _results(old: dict, new: dict, current_label: str) -> str:
    """Report both wordings, counting each text once even after multiple calls."""
    rows = []
    for variant, title in [("", "All"), *VARIANTS.items()]:
        for label, scores in [("Previous", old), (current_label, new)]:
            group = [
                r for k, r in scores.items() if not variant or k.endswith("/" + variant)
            ]
            m = metrics(group)
            correct, found, expected = m["mechanisms"]
            rows.append(
                [
                    title,
                    label,
                    _ratio(correct, expected),
                    _ratio(correct, found),
                    _ratio(*m["input_use"]),
                    _ratio(m["expanded"], len(group)),
                    _ratio(sum(r["supported"] for r in group), len(group)),
                    m["constructed"],
                    m["incorrect_previews"],
                ]
            )
    return _table(
        [
            "Wording",
            "Reader",
            "Correct / expected",
            "Precision",
            "Input use",
            "All fields",
            "All fields and citations",
            "Previews",
            "Previews with errors",
        ],
        rows,
    )


def _differences(score: dict) -> str:
    """Separate field errors from missing evidence and construction limits."""
    issues = [f"input {k}" for k, ok in score["inputs"].items() if not ok]
    if not score["init"]:
        issues.append("initialization")
    issues.extend(k for k, ok in score["additional"].items() if not ok)
    for kind in ("missing", "extra"):
        issues.extend(f"{kind} {m['kind']}" for m in score[kind])
    if score["expanded_exact"]:
        return "All fields match"
    return ", ".join(issues) or "Unresolved reading"


def _preview(record: dict, score: dict) -> str:
    """Flag equations that would be unsafe to promote on field agreement alone."""
    count = len(record["decision"].get("construction", {}).get("shortlist", []))
    if bool(count) != score["candidate"]:
        raise ValueError("Construction count differs from score")
    if not count:
        return "Unsupported" if score["status"] == "unsupported" else "None"
    if not score["expanded_exact"]:
        return f"Error in reading · {count} models"
    if not score["supported"]:
        return f"Check citations · {count} models"
    return f"{count} models"


def _panel(title: str, item: dict, row: dict, old: dict) -> str:
    """Show the exact evidence and question packets as escaped, inert text."""
    decision = item["decision"]
    corrections = "".join(f"<li>{escape(s)}</li>" for s in item["corrections"])
    source = item["clauses"]
    clauses = "\n".join(
        f"{key}  {source[key]}" for key in sorted(source, key=lambda k: int(k[1:]))
    )
    questions = "".join(
        _detail(name, value) for name, value in item["questions"].items()
    )
    reason = decision.get("reason") or row["status"]
    roles = {
        "previous": old["decision"].get("reply"),
        "current": decision.get("reply"),
        "reference": row["label"],
        "issues": decision.get("issues"),
        "uncited": row["uncited"],
    }
    return (
        f"<details><summary>{escape(title)} · {escape(_differences(row))}</summary>"
        f"<p>{escape(_preview(item, row))} · {escape(reason)}</p>"
        + (f"<ul>{corrections}</ul>" if corrections else "<p>No changes recorded.</p>")
        + _detail("Compare channel assignments with the reference", roles)
        + "<details><summary>Claims and cited text</summary>"
        + _citations(decision)
        + "</details>"
        + _detail("Public text", clauses)
        + _detail("Earlier 20B replies", old["raw"])
        + _detail("Effective interpretation", item["raw"])
        + f"<details><summary>Individual questions and replies "
        f"({len(item['questions'])})</summary>{questions}</details></details>"
    )


def _ablations(root: Path, old: dict) -> str:
    """Separate the effect of direct checks, sign and input questions and roles."""
    archive = root / "ablation.json"
    if not archive.exists():
        return ""
    results = sealed_read(archive)["summary"]
    labels = {
        "direct": "Literal checks",
        "policy-questions": "Follow-ups on instructions",
        "policy": "Both instruction checks",
        "roles-only": "Individual role questions",
        "combined": "All changes",
    }
    prior = metrics(list(old.values())) | {
        "extra_calls": 0,
        "supported": sum(x["supported"] for x in old.values()),
    }
    rows = []
    for label, group in [("Earlier reader after merging", prior)] + [
        (labels[k], results[k]) for k in labels if k in results
    ]:
        hit, found, total = group["mechanisms"]
        rows.append(
            [
                label,
                group["extra_calls"],
                _ratio(hit, total),
                _ratio(hit, found),
                _ratio(group["expanded"], group["texts"]),
                group["supported"],
                group["incorrect_previews"],
            ]
        )
    final = results.get("combined", results["direct"])
    if (
        final["readings"]
        != sealed_read(root / "interpretations.json")["artifact_sha256"]
    ):
        raise ValueError("Different saved readers")
    return (
        "<section><h2>What changed the result?</h2>"
        "<p>Each row starts from the same saved classifications. We count only the "
        "extra calls per row. The combined reading reuses replies.</p>"
        + _table(
            [
                "Variant",
                "Extra calls",
                "Correct / expected",
                "Precision",
                "All fields",
                "With evidence",
                "Incorrect previews",
            ],
            rows,
        )
        + "</section>"
    )


def _transfer(root: Path) -> str:
    """Report only the designated fields of independently written examples."""
    if not (root / "transfer.json").exists():
        return ""
    cases = json.loads((root / "transfer-checks.json").read_text())["cases"]
    studies = {"Literal checks": sealed_read(root / "transfer.json")}
    other = root / "language/scores.json"
    if other.exists():
        studies["20B on short excerpts"] = sealed_read(other)
    rows = []
    for label, study in studies.items():
        if study["cohort"] != content_hash(cases):
            raise ValueError("Different transfer set")
        m = study["metrics"]
        rows.append(
            [
                label,
                _ratio(*m["explicit_correct"]),
                _ratio(*m["false_assertions"]),
                _ratio(*m["complete"]),
                m.get("unknown", 0),
            ]
        )
    detail = []
    for c in cases:
        for k, v in studies["Literal checks"]["cases"][c["id"]]["fields"].items():
            detail.append(
                [
                    c["text"],
                    k,
                    v["expected"],
                    *[
                        s["cases"][c["id"]]["fields"][k]["found"]
                        for s in studies.values()
                    ],
                ]
            )
    return (
        "<section><h2>Unfamiliar instructions</h2>"
        "<p>Another agent wrote standalone examples before seeing the new rules. "
        "Only the designated fields are scored. When the rules find no evidence "
        "we score that as unspecified. The full reader can still use 20B. "
        "The separate language test gives 20B two short excerpts per call. "
        "This measures instruction reading alone, without the rest of the pipeline.</p>"
        + _table(
            [
                "Reader",
                "Explicit fields correct",
                "False assertions on silent fields",
                "All scored fields correct",
                "Unresolved fields",
            ],
            rows,
        )
        + "<details><summary>Inspect all instructions and answers</summary>"
        + _table(["Instruction", "Field", "Expected", *studies], detail)
        + "</details></section>"
    )


def render(root: Path, previous: Path) -> Path:
    """Write a standalone report only for identical task, wording and label pairs."""
    original, old, previous_review = _read(previous, replay=True)
    current, new, review = _read(root)
    tasks = sorted({k.rsplit("/", 1)[0] for k in new})
    keys = [f"{task}/{v}" for task in tasks for v in VARIANTS]
    if (
        previous_review != review
        or set(keys) != old.keys()
        or set(keys) != new.keys()
        or any(
            original[k]["text"] != current[k]["text"]
            or original[k]["clauses"] != current[k]["clauses"]
            or old[k]["label"] != new[k]["label"]
            for k in keys
        )
    ):
        raise ValueError("Different tasks, wording, labels or citation review")
    before, after = ({k for k in d if d[k]["expanded_exact"]} for d in (old, new))
    rows, panels = [], []
    for key in keys:
        task, variant = key.rsplit("/", 1)
        name = _name(task)
        title = VARIANTS[variant]
        now, prior = new[key], old[key]
        earlier = original[key].get("replay", original[key])
        rows.append(
            [
                name,
                title,
                "Yes" if prior["expanded_exact"] else "No",
                _differences(now),
                ", ".join(now["uncited"]) or "—",
                _preview(current[key], now),
            ]
        )
        panels.append(
            _panel(f"{name} · {title}", current[key], now, original[key] | earlier)
        )
    breakdown = _table(
        [
            "Task",
            "Text",
            "Matched before",
            "Current reading",
            "Missing citations",
            "Preview",
        ],
        rows,
    )
    errors = sum(r["candidate"] and not r["expanded_exact"] for r in new.values())
    weak = sum(
        r["candidate"] and r["expanded_exact"] and not r["supported"]
        for r in new.values()
    )
    label = (
        "Separate roles"
        if (root / "ablation.json").exists()
        and "combined" in sealed_read(root / "ablation.json")["summary"]
        else "Revised"
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Which channel plays each scientific role?</title>
    <style>{STYLE}details details{{margin-left:1em}}</style>
    <main><header><small>PHASE C / GPT-OSS-20B</small>
    <h1>Which channel plays each scientific role?</h1>
    <p>Complete readings went from {len(before)} to {len(after)} of {len(new)} texts.
    The reader gained {len(after - before)} full matches and lost {len(before - after)}.
    {sum(r["supported"] for r in new.values())} matched all fields and cited every
    reviewed requirement.</p>
    <a href="#cases">Find disagreements</a> ·
    <a href="#details">Inspect the evidence</a></header>
    <section><h2>Paired comparison</h2>
    <p>Each of the {len(tasks)} development tasks appears twice. The previous reader
    gave the mechanism type first. We count identical claims citing the same text
    once in that baseline. The comparison keeps both wordings of each task together.</p>
    {_results(old, new, label)}
    <p>A correct mechanism matches the type and all its channel assignments.
    Precision divides correct mechanisms by all those returned. A full match
    also requires the right input use, initial conditions and signs, with no
    extra mechanisms or unresolved issues. The citation check requires a reviewed
    passage for each mechanism and policy. Other passages may also be valid.
    It does not assess supporting quotes for individual roles separately.</p>
    <p class="bad">{errors} texts produced preview models despite a field error.
    {weak} more produced models with matching fields but incomplete citations.</p>
    <p>A preview counts a text for which the training-only constructor produced
    at least one model. Unsupported means the constructor could not represent
    the reading. No new model was fitted or selected here.</p></section>
    {_ablations(root, old)}{_transfer(root)}
    <section id="cases"><h2>Where the readings differ</h2>{breakdown}</section>
    <section id="details"><h2>Review the evidence</h2>
    <p>Open a text to see its field changes, cited passages, exact questions and
    answers. A missing answer is shown as <code>null</code>.</p>
    {"".join(panels)}</section></main></html>"""
    path = root / "REPORT.html"
    path.write_text(page, encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("output/role-reader-20261214")
    )
    parser.add_argument(
        "--previous",
        type=Path,
        default=Path("output/clause-reader-20261214/kind-first"),
    )
    args = parser.parse_args()
    print(render(args.root, args.previous))
