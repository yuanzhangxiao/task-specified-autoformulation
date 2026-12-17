"""Reconstruct both readers from their sealed jobs before loading any answers."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from pathlib import Path

from scripts import run_selected_reader as trial
from scripts.score_selected_reader import score

api = trial.api
GROUPS = {
    "influences": "Earlier · influences",
    "mixed": "Earlier · mixed",
    "fresh": "Fresh · mixed",
}
SIZES = trial.SIZES
CHECKS = ("selector_exact", "force_lines", "hidden", "semantic", "exact", "supported")
FRESH = {
    "prompts.json": "8d545af5f058d411f7a0afa2c84d90f85d2ba310097767b0997256aedcf24af3",
    "labels.json": "237ea5cf6da36436b50f831cab42183d47e16b9498188fd34aca09d10d622b25",
}


def evaluate(root: Path) -> dict:
    """Score both arms together. Require identical public inputs and fixed labels."""
    frozen = {size: trial.freeze(root, size) for size in SIZES}
    tasks, mapping = trial.cohort(root)
    sources = trial.sources(root)
    for name, sha in FRESH.items():
        if api._sha((sources["fresh"] / name).read_bytes()) != sha:
            raise ValueError("Changed independent evaluation set")
    keys = {k: api._parse((v / "labels.json").read_bytes()) for k, v in sources.items()}
    rows = {}
    for n, k in mapping.items():
        group, key = k.split("/", 1)
        case = {"group": group, "lines": tasks[n]["data"]["lines"]}
        for size in SIZES:
            parsed, cost = frozen[size][n]
            case[size] = {
                "parsed": parsed,
                "cost": cost,
                "score": score(parsed, keys[group][key]),
            }
        rows[k] = case
    return rows


def counts(rows: dict, size: str) -> Counter:
    """Count consequential errors separately from abstentions and repeated claims."""
    cnt = Counter()
    for case in rows.values():
        result = case[size]["score"]
        cnt.update({k: int(result[k]) for k in CHECKS})
        cnt.update(case[size]["cost"])
        cnt["content_match"] += int(result["content_match"])
        cnt["total"] += 1
        cnt["review"] += int(result["abstained"])
        cnt["wrong"] += int(result["accepted"] and not result["semantic"])
        for k in ("selected_lines", "expected_lines", "correct_lines"):
            cnt[k] += result[k]
    return cnt


def preferred(rows: dict) -> str:
    """Break ties by fewer incorrect approvals and finally by smaller size."""
    development = {k: v for k, v in rows.items() if v["group"] != "fresh"}

    def value(size):
        totals = counts(development, size)
        return totals["semantic"], -totals["wrong"], size == "20b"

    return max(SIZES, key=value)


def _parts(row: dict) -> str:
    """Display all role qualifiers without adding claims inferred for scoring."""
    relation = row["relation"] or {"type": "missing"}
    if relation["type"] == "influence":
        detail = f"{relation['source']} → {relation['target']}"
        if relation["delay"] == "required":
            detail += " · delayed"
        if relation["feedback"] == "nonlinear":
            detail += " · nonlinear feedback"
    else:
        detail = " · ".join(
            [relation["type"]]
            + [f"{k}={v}" for k, v in relation.items() if k != "type"]
        )
    return escape(f"{', '.join(row['evidence'])}  {row['force']}  {detail}")


def _reading(claims: list, hidden: list) -> str:
    lines = [_parts(c) for c in claims]
    items = "<br>".join(lines) or "No relationship specified"
    names = escape(", ".join(sorted(hidden)) or "none")
    return f"<p>{items}</p><small>Named hidden quantities · {names}</small>"


def _status(s: dict) -> str:
    if s["abstained"]:
        note = "Review · meaning correct" if s["content_match"] else "Review"
        return f'<span class="review">{note}</span>'
    if not s["semantic"]:
        return '<span class="wrong">Incorrect</span>'
    return (
        '<span class="ok">Correct</span>'
        if s["supported"]
        else '<span class="ok">Meaning correct</span>'
    )


def _case(k: str, case: dict) -> str:
    ref = case["20b"]["score"]
    public = "".join(
        f"<p><b>{escape(i)}</b> {escape(line)}</p>" for i, line in case["lines"].items()
    )
    reference = _reading(ref["expected"], ref["expected_hidden"])
    grid = [f"<div><b>Reference</b>{reference}</div>"]
    statuses = []
    for size in SIZES:
        r = case[size]
        p, s = r["parsed"], r["score"]
        claims = [c | {"relation": p["relations"][j]} for j, c in p["claims"].items()]
        hidden = [n for n, d in p["quantities"].items() if d["group"] == "hidden"]
        issues = escape(" · ".join(s["issues"]))
        status = _status(s)
        statuses.append(size.upper() + " " + status)
        evidence = "Exact evidence" if s["supported"] else "Check claims and citations"
        grid.append(
            f"<div><b>{size.upper()}</b> {status}{_reading(claims, hidden)}"
            f'<p class="note">{issues or evidence}</p></div>'
        )
    title = escape(next(iter(case["lines"].values())))
    return (
        f"<details><summary>{' &nbsp; '.join(statuses)}<br>{title}</summary>"
        f'<small>{escape(k)}</small>{public}<div class="grid">{"".join(grid)}</div>'
        "</details>"
    )


def _table(head: list, body: list) -> str:
    labels = "".join(f"<th>{escape(s)}</th>" for s in head)
    lines = "".join(
        "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>"
        for r in body
    )
    return (
        f'<div class="scroll"><table><thead><tr>{labels}</tr></thead>'
        f"<tbody>{lines}</tbody></table></div>"
    )


STYLE = """
body{font:17px/1.52 system-ui,sans-serif;color:#162e38;background:#f5f7f6;
max-width:1080px;margin:auto;padding:32px}h1{font:700 36px/1.15 Georgia,serif}
section,details{background:white;border:1px solid #d5deda;border-radius:10px;
padding:14px 22px;margin:14px 0}h2{font:700 24px Georgia,serif}
small,.note{color:#4b6270}
b{color:#254656}summary{cursor:pointer}summary::marker{color:#22746e}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:15px}
td,th{text-align:right;border-bottom:1px solid #dee4e0;padding:9px}
th{color:#426473}td:first-child,th:first-child{text-align:left;white-space:nowrap}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.grid div{background:#f2f6f6;padding:12px;overflow-wrap:anywhere;font-size:15px}
.ok,.wrong,.review{font-weight:650}.ok{color:#06654d}.wrong{color:#ad341d}
.review{color:#884e00}p{max-width:86ch}
@media(max-width:780px){body{padding:10px}.grid{grid-template-columns:1fr}}
"""


def render(rows: dict) -> str:
    sections = {
        group: {k: v for k, v in rows.items() if v["group"] == group}
        for group in GROUPS
    }
    winner = preferred(rows)
    body = []
    outcomes = []
    for group, data in {**sections, "all": rows}.items():
        label = GROUPS.get(group, "All cases")
        for size in SIZES:
            t = counts(data, size)
            body.append(
                [
                    label,
                    size.upper(),
                    t["total"],
                    t["selector_exact"],
                    t["force_lines"],
                    t["hidden"],
                    t["content_match"],
                    t["semantic"],
                    t["wrong"],
                    t["review"],
                    t["supported"],
                ]
            )
        pairs = Counter(
            tuple(bool(v[s]["score"]["semantic"]) for s in SIZES) for v in data.values()
        )
        outcomes.append(
            [
                label,
                pairs[True, True],
                pairs[True, False],
                pairs[False, True],
                pairs[False, False],
            ]
        )
    results = _table(
        [
            "Set",
            "Model",
            "Cases",
            "Lines",
            "Obligations",
            "Hidden",
            "Meaning",
            "Correct",
            "Incorrect",
            "Review",
            "With citations",
        ],
        body,
    )
    paired = _table(
        ["Set", "Both correct", "Only 20B", "Only 120B", "Neither"], outcomes
    )
    usage = []
    for size in SIZES:
        t = counts(rows, size)
        usage.append(
            [
                size.upper(),
                t["calls"],
                f"{t['tokens']:,}",
                t["invalid"],
                t["failed"],
                t["reserved"],
                t["unknown"],
                t["correct_lines"],
                t["selected_lines"] - t["correct_lines"],
                t["expected_lines"] - t["correct_lines"],
            ]
        )
    costs = _table(
        [
            "Model",
            "Calls",
            "Recorded tokens",
            "Invalid",
            "Failed",
            "Unconfirmed",
            "Unknown usage",
            "Found lines",
            "Extra",
            "Missed",
        ],
        usage,
    )
    texts = []
    for group, data in sections.items():
        texts.append(f"<h2>{GROUPS[group]}</h2>")
        texts.extend(_case(k, v) for k, v in sorted(data.items()))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Interpreting scientific specifications · Paired
readers</title><style>{STYLE}</style>
<body><small>PHASE C &nbsp; / &nbsp; PUBLIC TEXT ONLY &nbsp; / &nbsp;
GPT-OSS</small>
<h1>Which relationships must the model explain?</h1>
<p>Each reader first lists the sentences that specify relationships. It then
builds a variable
dictionary and interprets each selected passage using earlier context. Both
receive public
channel roles. Neither sees trajectories or the reference answers.</p>
<section><h2>Complete interpretations</h2>
<p>The development rule favors <b>{winner.upper()}</b> on the two earlier sets
combined.
The fresh set was withheld from this choice. One reading per model and case.</p>
{results}<p><b>Meaning</b> requires every intended relationship, qualification
and named
hidden quantity. It ignores redundant statements and citation differences. A
required
delayed influence implies the corresponding generic influence. The reverse is
false.</p>
<p><b>Correct</b> requires both matching meaning and runtime clearance.
<b>Incorrect</b> counts wrong readings that the runtime accepted.
<b>Review</b> counts flagged readings. These two columns and Correct sum to
Cases.
<b>With citations</b> requires exact claims, no repetitions and matching
evidence.</p>
<p class="note">Lines checks the complete set of selected sentence IDs.
Obligations also checks
required, optional or forbidden status and multiplicity. Hidden checks the set
of named
hidden symbols, including cases with none. Each column counts whole
documents.</p></section>
<section><h2>Where did the models differ?</h2>{paired}
<h2>Requests and sentence selection</h2>{costs}
<p class="note">Found, extra and missed count distinct sentences within
documents. Invalid answers
and runtime flags remain in the denominators. A successful empty list is
permitted.
This study covers short specifications with supplied channel roles. The 16 full
benchmark
documents belong to an earlier study.</p></section>
<h1>Read each specification</h1><p>Expand any row to compare the reference with
the two readings.</p>
{"".join(texts)}</body></html>"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.ROOT)
    root = cli.parse_args().root
    rows = evaluate(root)
    api._write(root / "scores-with-review.json", api._encode(rows))
    (root / "REPORT.html").write_text(render(rows), encoding="utf-8")
    for group in [*GROUPS, None]:
        part = {k: v for k, v in rows.items() if group is None or v["group"] == group}
        for size in SIZES:
            print(group or "overall", size, dict(counts(part, size)))
    print("Preferred on development cases", preferred(rows))


if __name__ == "__main__":
    main()
