"""Compare the complete interpretations with short, independent role questions."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import report_role_reader as report
from scripts import run_constraint_reader as run
from scripts import score_constraint_reader as score

_table = report._table
_detail = report._detail


def _probes(root: Path, arm: str, heading: str) -> str:
    """Show all decisions, including missing receipts and unsafe assertions."""
    base = root / "results" / arm
    answers = sealed_read(base / "short-decisions.json")
    judged = sealed_read(base / "short-scores.json")
    plan = sealed_read(root / arm / "questions.json")
    if (
        judged["decisions"] != answers["artifact_sha256"]
        or answers["sources"]["plan"] != plan["artifact_sha256"]
        or answers["tasks"].keys() != judged["tasks"].keys()
    ):
        raise ValueError("Different short cases or reader version")
    labels = ["First 20B reading", "Unique assignments only", "With clarification"]
    rows = []
    for mode, name in zip(score.MODES, labels, strict=True):
        s = judged["summary"][mode]
        rows.append(
            [
                name,
                f"{s['match']}/{s['total']}",
                s["supported"],
                s["correct_abstention"],
                s["accepted"],
                s["correct_accepted"],
                s["wrong_positive"],
                s["wrong_dismissal"],
            ]
        )
    summary = _table(
        [
            "Reading",
            "Exact type and roles",
            "With support",
            "Correct abstentions",
            "Accepted",
            "Correct accepted",
            "Wrong claims",
            "Wrong dismissals",
        ],
        rows,
    )
    gained = lost = 0
    decisions, details = [], []
    for k, item in sorted(answers["tasks"].items()):
        marked = judged["tasks"][k]
        first = marked["scores"]["first"]["match"]
        final = marked["scores"]["clarified"]["match"]
        gained += final and not first
        lost += first and not final
        hypothesis = item["modes"]["clarified"]
        verdict = (
            "Correct"
            if final
            else ("Wrong" if hypothesis["accepted"] else "No decision")
        )
        decisions.append(
            [
                k,
                marked["label"]["relation"]["kind"],
                item["modes"]["first"]["relation"]["kind"],
                len(item["plan"]["options"]),
                hypothesis["relation"]["kind"],
                hypothesis["status"],
                verdict,
            ]
        )
        details.append(
            _detail(
                k + " · " + verdict,
                {
                    "sentences": item["data"]["lines"],
                    "highlighted": item["evidence"],
                    "first": item["prior"],
                    "clarification": item["reply"],
                    "decision": hypothesis,
                    "reference": marked["label"],
                    "alternatives": item["plan"]["options"],
                },
            )
        )
    counts = Counter(r["retained"] for r in judged["tasks"].values())
    outcomes = Counter(
        (
            "No correct option"
            if not marked["retained"]
            else "Correct"
            if marked["scores"]["clarified"]["match"]
            else "Inconsistent combination"
            if answers["tasks"][k]["modes"]["clarified"]["status"]
            == "inconsistent_choice"
            else "Other error with correct option available"
        )
        for k, marked in judged["tasks"].items()
        if marked["retained"] is not None
    )
    bars = "".join(
        f'<div style="flex:{count};background:{color}">{count}</div>'
        for name, color in [
            ("Correct", "#087768"),
            ("Inconsistent combination", "#8e4a1a"),
            ("Other error with correct option available", "#963856"),
            ("No correct option", "#45596b"),
        ]
        if (count := outcomes[name])
    )
    breakdown = " · ".join(
        f"{outcomes[name]} {name.lower()}"
        for name in (
            "Correct",
            "Inconsistent combination",
            "Other error with correct option available",
            "No correct option",
        )
        if outcomes[name]
    )
    calls = sum(r["plan"]["status"] == "question" for r in answers["tasks"].values())
    invalid = sum(r["prior"] is None for r in answers["tasks"].values())
    missing = sum(
        r["plan"]["status"] == "question" and r["reply"] is None
        for r in answers["tasks"].values()
    )
    columns = ["Case", "Reference", "First", "Options", "Final", "Decision", "Result"]
    return f"""<section><h2>{escape(heading)}</h2>
    <p>The solver retained the reference choice in <b>{counts[True]} of
    {counts[True] + counts[False]}</b> cases with a definite answer. It asked
    {calls} follow-ups. Compared with the first reading, <b>{gained}</b>
    answers became correct and <b>{lost}</b> ceased to be correct.</p>
    {summary}
    <h3>Cases with a definite answer</h3><div class="breakdown">{bars}</div>
    <p>{breakdown}.</p>
    <p class="caption">The first pass had {invalid} invalid or missing replies.
    The clarification pass had {missing}. Every row stays in the denominator.
    An explicit, correct abstention counts toward exact answers. It does not
    count as acceptance. A dismissal asserts that no relationship is required.
    An accepted relationship can still cite the wrong sentence.</p>
    {_table(columns, decisions)}
    <details><summary>Inspect the evidence and alternatives for every case</summary>
    {"".join(details)}</details></section>"""


def _documents(root: Path) -> str:
    """Compare identical public documents against the same reviewed contract."""
    path = root / "results/archive"
    old, baseline, support = report._read(run.prev.ROOT / "completion")
    versions = {"Previous": (old, baseline)}
    for mode, title in (("direct", "Targeted"), ("reviewed", "Reviewed + targeted")):
        tasks, rows, version = report._read(path / mode)
        if (
            version != support
            or tasks.keys() != old.keys()
            or any(t["text"] != old[k]["text"] for k, t in tasks.items())
        ):
            raise ValueError("Different public texts or independent support audit")
        versions[title] = tasks, rows
    result = []
    for label, (records, rows) in versions.items():
        m = report.metrics(list(rows.values()))
        hits, names, total = m["mechanisms"]
        origs = sum(
            v["expanded_exact"] for k, v in rows.items() if k.endswith("/original")
        )
        calls = sum(len(item["reviews"]) for item in records.values())
        if label == "Targeted":
            calls += sum(r["sign_review"] for r in records.values())
        elif label == "Reviewed + targeted":
            calls += sum(len(item["reviews"]) for item in old.values())
        result.append(
            [
                label,
                calls,
                origs,
                m["expanded"] - origs,
                f"{m['expanded']}/{m['texts']}",
                sum(v["supported"] for v in rows.values()),
                f"{hits}/{total}",
                names - hits,
                report._ratio(*m["input_use"]),
                m["constructed"],
                m["incorrect_previews"],
            ]
        )
    table = _table(
        [
            "Reader",
            "Follow-ups",
            "Original",
            "Reworded",
            "All fields",
            "With support",
            "Mechanisms",
            "Extra",
            "Input use",
            "Previews",
            "Wrong previews",
        ],
        result,
    )
    detail, examples, changes = [], [], []
    for k in sorted(old):
        title = (
            report._name(old[k]["release"])
            + " · "
            + report.VARIANTS[k.rsplit("/", 1)[1]]
        )
        detail.append(
            [title]
            + [report._differences(rows[k]) for t, rows in versions.values()]
            + [
                report._preview(t[k], rows[k])
                for name, (t, rows) in versions.items()
                if name != "Previous"
            ]
        )
        latest, score_row = versions["Reviewed + targeted"]
        if baseline[k]["expanded_exact"] != score_row[k]["expanded_exact"]:
            recovered = score_row[k]["expanded_exact"]
            state = "Recovered" if recovered else "New disagreement"
            issue = report._differences(baseline[k] if recovered else score_row[k])
            changes.append(
                f"<li><b>{escape(state)} · {escape(title)}</b> ({escape(issue)})</li>"
            )
            if not recovered:
                options = latest[k]["plans"]
                for plan in options.values():
                    if plan["status"] != "question":
                        continue
                    fields = set().union(*plan["options"].values()) - {"kind"}
                    differing = {
                        role
                        for role in fields
                        if len({opt.get(role) for opt in plan["options"].values()}) > 1
                    }
                    names = {
                        opt.get(f)
                        for f in differing
                        for opt in plan["options"].values()
                    }
                    quotes = [
                        s
                        for s in old[k]["clauses"].values()
                        if any(
                            run.reader.role_evidence.mentions(s, n)
                            for n in names
                            if n and n not in run.solver.SPECIAL
                        )
                    ]
                    if quotes:
                        changes.append(
                            "<li>Public wording · " + escape(" ".join(quotes)) + "</li>"
                        )
        output = {"sentences": old[k]["clauses"], "reference": baseline[k]["label"]}
        for name, (tasks, rows) in versions.items():
            task = tasks[k]
            output[name] = {
                "interpreted": task["decision"].get("reply"),
                "trace": task["corrections"],
                "missing_support": rows[k]["uncited"],
                "reason": task["decision"].get("reason")
                or task["decision"].get("issues"),
                "assumed_signs": task["decision"].get("assumed_nonnegative"),
                "replies": task["reviews"],
                "alternatives": {
                    slot: plan["options"]
                    for slot, plan in task.get("plans", {}).items()
                },
            }
        examples.append(_detail(title, output))
    cases = _table(
        [
            "Public task",
            "Previous",
            "Targeted",
            "Reviewed + targeted",
            "Targeted preview",
            "Reviewed preview",
        ],
        detail,
    )
    return f"""<section><h2>Eight tasks, each in two wordings</h2>
    <p>These development cases reuse the same staged 20B readings. Previous
    includes independent reviews. Targeted starts from the staged readings
    and asks only about surviving alternatives and a disputed sign. Reviewed +
    targeted also uses the earlier independent reviews. Call counts exclude
    the shared initial stages and the separate short questions.</p>{table}
    <h3>What changed after adding targeted review?</h3>
    <ul>{"".join(changes)}</ul>
    <p>The full score covers mechanism roles, input use, initialization and sign
    requirements. With support additionally requires the reviewed clauses.
    A preview means at least one training-only construction survived the
    structural checks. A correct reading may still lack a supported constructor.
    No parameters were fitted in this experiment. The detailed records list
    any additional sign assumptions made by the constructor.</p>{cases}
    <details><summary>Inspect exact readings, alternatives and corrections</summary>
    {"".join(examples)}</details></section>"""


def render(root: Path) -> Path:
    """Render static HTML from the linked decision and score records."""
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Interpreting public specifications</title><style>{report.STYLE}
    .breakdown{{display:flex;color:white;gap:3px;text-align:center;
    line-height:2.2;font-weight:600;border-radius:6px;overflow:hidden}}
    h3{{margin-top:1.5em}}
    </style>
    <main><header><small>PHASE C · INTERPRETATION STUDY</small>
    <h1>When should the reader ask again?</h1>
    <p>GPT-OSS-20B identifies a claim. The runtime enumerates compatible assignments
    and checks the cited quantities. Remaining alternatives trigger one focused
    question. A unique assignment is conditional on what the first pass recognized.</p>
    </header>
    <section><h2>What the short cases measure</h2>
    <p>Each case already highlights the passage to interpret. It tests the
    relationship and its participants within a fixed vocabulary. Discovering
    the relevant passage in a long document is a separate task. All decisions
    were saved before the scorer opened the corresponding answer key.</p></section>
    {_probes(root, "fresh", "Independent short examples")}
    {_documents(root)}
    {_probes(root, "archive", "Earlier short examples · development only")}
    </main></html>"""
    path = root / "REPORT.html"
    path.write_text(html, encoding="utf-8")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    print(render(cli.parse_args().root))
