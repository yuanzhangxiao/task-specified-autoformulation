"""Render public interpretations, forecasts and a separate old refit audit."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import run_role_constraints as trial
from scripts import staged_interpretation_20b as staged
from scripts.report_input_routes import _chart
from scripts.report_public_interpretation import STYLE, _detail, _name, _num, _table


def _fraction(items: list[dict], field: str) -> str:
    return f"{sum(i.get(field) == 'verified' for i in items)}/{len(items)}"


def _score_text(audit: dict) -> str:
    if not audit:
        return "Abstained"
    if audit["status"] == "verified":
        return "Exact"
    return ", ".join(audit["reasons"]) or "Unavailable"


def _omissions(reply: dict, binding: dict) -> str:
    """Compare two public-only readings without changing either of them."""
    if not binding:
        return "No rule assignment"
    if reply.keys() != binding.keys():
        return "Incomplete reply"
    missing = []
    for key, expected in binding.items():
        got = reply[key]
        if got == expected:
            continue
        if (
            not key.startswith("m")
            or not isinstance(got, dict)
            or got.keys() != expected.keys()
        ):
            return "Different decision"
        for field, value in expected.items():
            if got[field] == value:
                continue
            if got[field] != "none" or field == "kind":
                return "Different decision"
            missing.append(f"{key}.{field} = {value}")
    return ", ".join(missing) or "Already agrees"


def _language(tasks: dict, comparison: dict) -> str:
    """Weight unique prompts once and list every field that differs."""
    unique, table, details = {}, [], []
    for task, llm in comparison.items():
        row = tasks[task]
        label = row["label"]
        sample = {
            "single": row["previous_interpretation"]["status"],
            "staged": llm["audit"]["status"],
            "rules": row.get("audit", {}).get("status"),
            "single_errors": row["previous_interpretation"]["reasons"],
            "staged_errors": llm["audit"]["reasons"],
        }
        if label in unique:
            if unique[label] != sample:
                raise ValueError("Same prompt produced different interpretations")
            continue
        unique[label] = sample
        table.append(
            [
                label,
                _name(task),
                _score_text(row["previous_interpretation"]),
                _score_text(llm["audit"]),
                _score_text(row.get("audit", {})),
                _omissions(llm["reply"], row.get("reply", {})),
            ]
        )
        details.append(
            _detail(
                f"{label} · {_name(task)}",
                {
                    "one_call": row["previous_reply"],
                    "stages": llm["parts"],
                    "staged_compilation": llm.get("detail", llm["status"]),
                    "deterministic": row.get("reply"),
                    "review_only": llm["audit"]["expected"],
                },
            )
        )
    values = list(unique.values())
    restricted = [v for v in values if v["rules"]]
    fields = []
    for caption, prefix in [
        ("External input use", "inputs."),
        ("Initialization", "initialization"),
        ("Mechanism fields", "m"),
        ("All fields", ""),
    ]:
        fields.append(
            [
                caption,
                *[
                    sum(err.startswith(prefix) for v in restricted for err in v[key])
                    for key in ("single_errors", "staged_errors")
                ],
            ]
        )
    return (
        '<section id="language"><h2>Which fields did the interpreters recover?</h2>'
        "<p>All methods read the public text and declared channel roles. "
        "The staged 20B experiment split input use and initialization from individual "
        "mechanism questions. It also clarified the instructions and restricted "
        "answer types. A match requires exact agreement with the review labels, "
        "including how baseline auxiliaries are classified. A different answer can "
        "represent a defensible modeling choice. Both LLM comparisons were kept "
        "outside the deterministic fit and selection process.</p>"
        + _table(
            ["Distinct public prompts", "20B, one call", "20B, staged", "Rules"],
            [
                [desc, *[_fraction(group, f) for f in ["single", "staged", "rules"]]]
                for desc, group in [
                    ("Newly executable", restricted),
                    ("All previous abstentions", values),
                ]
            ],
        )
        + "<h3>Field disagreements on newly executable prompts</h3>"
        "<p>One clause can affect several fields. Each prompt counts once.</p>"
        + _table(["Disagreements", "One call", "Staged"], fields)
        + "<h3>Which differences were omissions?</h3><p>The middle columns list "
        "differences from the independent review. The last column compares staged "
        "20B with the public-only rules. It shows a missing value only if every "
        "other decision agrees. This retrospective comparison made no edits. "
        "A correct classification alone cannot supply an executable equation.</p>"
        + _table(
            [
                "Text",
                "Example variant",
                "One call",
                "Staged",
                "Rules",
                "What would bring staged 20B into agreement with the rules?",
            ],
            table,
        )
        + "".join(details)
        + _detail(
            "20B instructions for input use and initialization",
            staged.SYSTEM + staged.POLICY,
        )
        + _detail("20B instructions per mechanism", staged.SYSTEM + staged.RELATION)
        + "</section>"
    )


def _refits(replay: dict) -> str:
    panel, details = [], []
    for task, case in replay["cases"].items():
        a, b, c = (case[k] for k in ["original", "refit", "extended"])
        formula = c["extension"]
        panel.append(
            [
                _name(task),
                f"{formula['target']} ← tanh({formula['source']})",
                _num(a["training_nmse"]),
                _num(b["training_nmse"]),
                _num(c["training_nmse"]),
                f"{len(b['excess'])}/{b['count']}",
                f"{len(c['excess'])}/{c['count']}",
                ", ".join(c["first_reasons"]) or "Pass",
            ]
        )
        details.append(
            _detail(_name(task) + " · all event violations and paired responses", case)
        )
    return (
        '<section id="refits"><h2>Why did the seven earlier term additions fail?</h2>'
        "<p>This separate replay compares the original vector with two refits. "
        "An added coefficient starts at zero. Fitting can move all coefficients. "
        "A lower mean error can hide worse accuracy on a single event. "
        "A violation means an event and target exceeds the larger of 1.1 times its "
        "original NMSE and 0.0001. Here we evaluate even those checks that were "
        "skipped after an earlier rejection. Drivers are standardized.</p>"
        + _table(
            [
                "Variant",
                "Edited equation",
                "Train original",
                "Refit",
                "Extended",
                "Violations refit",
                "Violations extended",
                "First rejection",
            ],
            panel,
        )
        + "<p>For a term b·x + a·tanh((x-μ)/s), holding the states fixed, the "
        "slope lies between b and b + a/s. Where the original sign test "
        "required a constant slope, the details include this additional bound "
        "when applicable. It describes a local derivative only.</p>"
        + "".join(details)
        + "</section>"
    )


def _case(root: Path, task: str, row: dict, idx: int, settings: dict) -> str:
    packet = trial.run.base.PUBLIC / settings["releases"][task]
    text = (packet / "proposer_prompt.txt").read_text()
    record = settings["inputs"] | settings["abstentions"]
    if content_hash(text) != record[task]["prompt"]:
        raise ValueError("Public prompt changed")
    parts = [
        f'<article id="v{idx}"><small>{escape(row["label"])} · {escape(task)}</small>',
        f"<h2>{escape(_name(task))}</h2>",
        _detail("Full public prompt", text),
    ]
    if "reply" in row:
        parts.append(
            _detail(
                "Role assignments and independent review",
                {"roles": row["reply"], "audit": row["audit"]},
            )
        )
    if "contract" in row:
        contract = row["contract"]
        parts.append(_detail("Construction constraints and assumptions", contract))
        parts.append(
            _detail(
                "Search outcomes",
                {
                    k: row[k]
                    for k in [
                        "fits",
                        "qualified",
                        "first_barriers",
                        "attempted_repair",
                        "choices",
                    ]
                },
            )
        )
    if row.get("skipped"):
        parts.append(
            "<h3>An input was used but its measured response failed</h3>"
            "<p>The revision step looked for unused inputs. These parents "
            "already used every input and received no further edit. "
            "The table shows rejected training candidates in order of "
            "mean training error. No rejected fit entered selection.</p>"
        )
        parts.append(
            _table(
                [
                    "Parent",
                    "Train NMSE",
                    "Input",
                    "Direct uses",
                    "Measured target",
                    "Time",
                    "Observed Δ",
                    "Predicted Δ",
                    "Response RMSE",
                ],
                [
                    [
                        c["candidate"].rsplit("-", 1)[-1],
                        _num(c["training_nmse"]),
                        c["driver"],
                        ", ".join(c["receiving"]),
                        c["target"],
                        _num(p["peak_time"]),
                        _num(p["observed"]),
                        _num(p["predicted"]),
                        _num(p["rmse"]),
                    ]
                    for c in row["skipped"]
                    for p in c["pairs"]
                ],
            )
        )
    if "result" in row:
        result = row["result"]
        parts.append(
            f"<p>Selected <b>{escape(row['leader'])}</b> · "
            f"Training NMSE {_num(result['train'])} · "
            f"Validation NMSE {_num(result['nmse'])}</p>"
        )
        checks = []
        for name, item in row["inputs"].items():
            for pair in item.get("contrast", {}).get("pairs", []):
                checks.append(
                    [
                        name,
                        item["comparison_target"],
                        f"{pair['on']} - {pair['off']}",
                        _num(pair["peak_time"]),
                        _num(pair["observed"]),
                        _num(pair["predicted"]),
                        _num(pair["rmse"]),
                        ", ".join(pair["changed_auxiliaries"]) or "—",
                    ]
                )
        if checks:
            parts.append(
                "<h3>Difference between training events</h3>"
                + _table(
                    [
                        "Input",
                        "Target",
                        "Pair",
                        "Time",
                        "Observed Δ",
                        "Predicted Δ",
                        "Response RMSE",
                        "Other changed signals",
                    ],
                    checks,
                )
            )
        parts.append(
            _detail(
                "Equations, initial conditions and fitted values",
                {k: result[k] for k in ("equations", "initializers", "parameters")},
            )
        )
        parts.append(
            _detail(
                "Effective dependencies and response checks",
                {"sources": row["dependencies"], "inputs": row["inputs"]},
            )
        )
        parts.append(
            _detail(
                "Independent checks after training",
                {k: result[k] for k in ("profile", "per_target", "reasons")},
            )
        )
        parts.append("<h3>Validation forecasts</h3>")
        parts.append(
            _chart(
                root,
                f"v{idx}",
                [("Forecast", result["curves"])],
                sorted(result["per_target"]),
            )
        )
    else:
        detail = row.get("detail", "No candidate passed the training checks.")
        parts.append(f"<p>{escape(detail)}</p>")
    return "".join(parts) + '<p><a href="#top">Summary ↑</a></p></article>'


def render(root: Path, shadow: Path) -> Path:
    scores = sealed_read(root / "scores.json")
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "frozen.json")
    review = sealed_read(shadow / "review.json")
    llm = sealed_read(shadow / "frozen.json")
    index = sealed_read(shadow / "stages.json")
    replay = sealed_read(root / "extension_replay.json")
    if (
        scores["training"] != lock["artifact_sha256"]
        or lock["plan"] != plan["artifact_sha256"]
        or review["frozen"] != llm["artifact_sha256"]
        or llm["index"] != index["artifact_sha256"]
    ):
        raise ValueError("Evidence is for a different experiment")
    rows = scores["tasks"]
    new = {k: v for k, v in rows.items() if not v["protected"]}
    if set(new) != set(review["tasks"]):
        raise ValueError("Unmatched interpretation cohorts")
    for k in new:
        settings = plan["settings"]
        item = (settings["inputs"] | settings["abstentions"])[k]
        if any(item[f] != index["tasks"][k][f] for f in ("training", "prompt")):
            raise ValueError("Mismatched public inputs")
    focus = [v for v in new.values() if "reply" in v]
    cards = [
        (len(focus), len(new), "Earlier abstentions reaching fitting"),
        (sum(c["verified"] for c in focus), len(focus), "New verified forecasts"),
        (
            sum(c["protected"] and c["verified"] for c in rows.values()),
            len(rows) - len(new),
            "Previous forecasts reproduced",
        ),
        (sum(c["verified"] for c in rows.values()), len(rows), "Overall coverage"),
    ]
    stats = "".join(
        f'<div class="stat"><b>{n}/{total}</b>{note}</div>' for n, total, note in cards
    )
    header = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Public interpretation and forecasts</title><style>{STYLE}</style>
    <main><header id="top"><small>PHASE C / PUBLIC INTERPRETATION</small>
    <h1>What does the task actually require?</h1>
    <p>Use public text to identify required inputs, pathways and exclusions.
    Keep unspecified destinations open for training to determine.
    The same rules run across the development suite.</p>
    <div class="grid">{stats}</div>
    <a href="#language">20B comparison</a> ·
    <a href="#refits">Earlier term additions</a></header>"""
    cases, table = [], []
    order = sorted(rows, key=lambda k: (rows[k]["protected"], "fits" not in rows[k], k))
    for idx, task in enumerate(order):
        row = rows[task]
        r = row.get("result", {})
        status = (
            "Verified"
            if row["verified"]
            else {
                "training": "No training pass",
                "interpretation": "Abstained",
                "selected": "Review or forecast failed",
            }[row["stage"]]
        )
        table.append(
            [
                _name(task),
                "Previous" if row["protected"] else "New",
                status,
                f"{row['qualified']}/{row['fits']}" if "fits" in row else "—",
                row.get("repairs", "—"),
                _num(r.get("train")),
                _num(r.get("nmse")),
            ]
        )
        cases.append(_case(root, task, row, idx, plan["settings"]))
    overview = _table(
        [
            "Variant",
            "Group",
            "Result",
            "Qualified / fits",
            "Via repair",
            "Train NMSE",
            "Val NMSE",
        ],
        table,
    )
    for idx, task in enumerate(order):
        text = escape(_name(task))
        overview = overview.replace(
            f"<td>{text}</td>", f'<td><a href="#v{idx}">{text}</a></td>'
        )
    page = (
        header + "<section><h2>From interpretation to forecast</h2>"
        "<p>Click a variant for its prompt, assumptions, model and trajectories. "
        "Qualification requires training checks. Verification adds independent "
        "mechanism checks and validation replay of the training winner. No "
        "validation error cutoff was used. These variants share prompts and data. "
        "They do not represent independent task families.</p>"
        + overview
        + "</section>"
        + _language(rows, review["tasks"])
        + _refits(replay)
        + "".join(cases)
        + "</main></html>"
    )
    report = root / "REPORT.html"
    report.write_text(page)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.ROOT)
    cli.add_argument("--shadow", type=Path, default=staged.ROOT)
    options = cli.parse_args()
    print(render(options.root, options.shadow))
