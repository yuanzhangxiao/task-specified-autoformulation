"""Render a self-contained review of the paired language experiment."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import check_hybrid_reference as reference_check
from scripts import run_prose_reader as trial
from scripts import score_prose_reader as analysis
from scripts.report_public_interpretation import STYLE, _detail, _name, _table

REFERENCE = reference_check.ROOT
VARIANTS = ("original", "independent")


def _regression(root: Path) -> str:
    summary = sealed_read(root / "summary.json")
    decision = sealed_read(root / "selection.json")
    contracts = sealed_read(root / "contracts.json")
    if (
        summary["contract_record"] != contracts["artifact_sha256"]
        or decision["contracts"] != contracts["artifact_sha256"]
        or summary["selection"] != decision["artifact_sha256"]
    ):
        raise ValueError("Unmatched regression records")
    count = summary["verified"]
    rows = []
    for key, route in contracts["routes"].items():
        record = summary["forecasts"].get(key)
        rows.append(
            [
                _name(key),
                route,
                decision["leaders"].get(key) or "—",
                f"{record['nmse']:.6g}" if record else "—",
            ]
        )
    return f"""<section id="reference"><h2>Did the original results change?</h2>
    <p>The dispatcher reproduced {summary["contracts"]} contracts and
    {summary["abstentions"]} abstentions. A replay of {summary["receipts"]}
    archived fit receipts selected the same {count} winners. Reintegrating their
    equations with their saved coefficients reproduced all {count} validation
    forecasts, NMSEs and mechanism audits exactly. There was no refitting.
    The runtime matched and the source tree changed.</p>
    <details><summary>Original development forecasts</summary>
    {_table(["Task", "Reader", "Selected candidate", "Validation NMSE"], rows)}
    </details></section>"""


def _results(root: Path, control: dict) -> tuple[str, dict, dict]:
    scored = sealed_read(root / "comparison.json")
    answers = sealed_read(root / "interpretations.json")
    if (
        answers["artifact_sha256"] != scored["readings"]
        or answers["rules"] != control["artifact_sha256"]
    ):
        raise ValueError("Mismatched controls or answers")
    rows = []
    stages = []
    for name, log in answers["usage"].items():
        count = sum(r["status"] == "valid" for r in log.values())
        tokens = sum(r.get("usage", {}).get("total_tokens", 0) for r in log.values())
        stages.append([name, len(log), count, f"{tokens:,}"])
    for variant in VARIANTS:
        items = [r for k, r in scored["tasks"].items() if k.endswith("/" + variant)]
        stats = analysis.metrics(items)
        right, total = stats["input_use"]
        hits, returned, needed = stats["mechanisms"]
        rows.append(
            [
                variant.title(),
                stats["rules"],
                f"{hits}/{needed}",
                returned,
                f"{right}/{total}",
                stats["init"],
                stats["exact"],
                stats["expanded"],
                stats["constructed"],
                stats["new_correct"],
                stats["incorrect_previews"],
            ]
        )
    page = """<section><h2>Outcomes for eight tasks per wording</h2>
    <p>Each mechanism must have the right type and all applicable roles.
    Mechanism order is immaterial. An extra requirement prevents exact agreement.
    The legacy record covers input use, initialization and the mechanism roles.
    The extended check also covers target signs, the separate initial conditions
    and missing evidence. The line references are inspectable claims.
    A reference to an existing line alone cannot certify its meaning.</p>"""
    page += _table(
        [
            "Text",
            "Rules accepted",
            "Mechanisms correct",
            "Returned",
            "Input use",
            "Initial policy",
            "Exact",
            "Extended",
            "Shortlists",
            "New exact shortlists",
            "Mismatched shortlists",
        ],
        rows,
    )
    page += """<p>A new exact shortlist requires a rule abstention, agreement with
    the extended review and at least one model passing pre-fit checks. We
    additionally require removal rates to reach the affected stock. Reachability
    cannot prove the correct sign or magnitude. A mismatched shortlist has
    equations but fails the extended review.
    Neither outcome changes a selected model. Optional baseline choices reflect
    a modeling convention. Expand each record to inspect them separately.</p>"""
    page += _table(["Stage", "Calls", "Valid responses", "Observed tokens"], stages)
    return (
        page
        + _detail("Existing numerical safeguards", answers["training_guards"])
        + "</section>",
        answers["tasks"],
        scored["tasks"],
    )


def _record(record: dict, comparison: dict) -> str:
    decision = record["decision"]
    errors = [n for n, v in comparison["additional"].items() if not v]
    display = {
        "projected response": decision.get("reply"),
        "review": comparison["label"],
        "missing relations": comparison["missing"],
        "extra relations": comparison["extra"],
        "agreement excluding optional baseline": comparison["without_baseline"],
        "other fields with discrepancies": errors,
        "reason": decision.get("reason"),
        "check findings": decision.get("issues"),
    }
    family = decision.get("candidate", {})
    return (
        _detail("Decisions and discrepancies", display)
        + _detail("Cited evidence and available measurements", decision.get("evidence"))
        + _detail(
            "Constructor assumptions",
            {
                "modeling choices": family.get("assumptions"),
                "inferred signs": decision.get("assumed_nonnegative"),
                "training-only construction": decision.get("construction"),
            },
        )
        + _detail("Both stages of the 20B reply", record["raw"])
    )


def render(root: Path, folder: Path, reference: Path, *, pending: bool = False) -> Path:
    control = analysis.controls(root, folder)
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Interpreting independently written scientific tasks</title>
    <style>{STYLE} .sides{{display:grid;grid-template-columns:repeat(auto-fit,
    minmax(min(420px,100%),1fr));gap:20px}}.sides div{{min-width:0}}</style>
    <main><header><small>PHASE C / PUBLIC INSTRUCTIONS</small>
    <h1>Does wording change the model requirements?</h1>
    <p>Eight independent rewrites preserve the scientific requirements.
    A separate writer received only the public texts. Each request contains
    one version and the channel groups, with no numerical observations,
    benchmark IDs or reference answers. The topics are familiar to the developers.
    This tests wording transfer within those topics.</p>
    <a href="#reference">Forecast regression</a> ·
    <a href="#compare">Compare the prompts</a></header>"""
    page += """<section><h2>What the reader decides</h2>
    <p>First, read the whole specification. Identify the input policy, initial
    conditions, explicitly constrained signs and up to three scientific
    requirements with evidence. Next, bind each requirement to eligible channels.
    A data column can be available without being a required model input.
    The constructor separately chooses mathematical assumptions, such as
    adding an auxiliary to a latent rate.</p>
    <p>The established rules retain priority. For the experiment 20B sees all
    sixteen texts, including those that the rules already support. We try
    construction separately with the proposed interpretations, without publishing
    a new forecast or using evaluation labels to choose the equations.</p></section>"""
    page += "<section><h2>20B instructions</h2>"
    page += _detail("First request for each text", trial.reader.READ)
    page += _detail(
        "Second request for each identified relationship", trial.reader.BIND
    )
    page += "</section>"
    if pending:
        answers, scores = {}, {}
        page += """<section><strong>20B results pending.</strong> Only the rule
        checks and earlier forecast replay are included.</section>"""
    else:
        summary, answers, scores = _results(root, control)
        page += summary
    page += _regression(reference)
    rows, panels = [], []
    cases = trial.pairs(folder)
    for k in cases:
        if not k.endswith("/original"):
            continue
        name = k.split("/")[0]
        sides = ""
        for variant in VARIANTS:
            key = f"{name}/{variant}"
            ctrl = control["inputs"][key]
            detail = scores.get(key)
            decision = answers.get(key, {}).get("decision", {})
            count = len(decision.get("construction", {}).get("shortlist", []))
            rows.append(
                [
                    _name(name),
                    variant,
                    ctrl["route"],
                    ("Yes" if detail["exact"] else "No") if detail else "—",
                    decision.get("status", "—"),
                    count if detail else "—",
                ]
            )
            text = trial.reader.lines(cases[key][1])
            displayed = "\n".join(f"{line}  {s}" for line, s in text.items())
            sides += f"<div><h3>{escape(variant.title())}</h3>"
            sides += _detail("Numbered task", displayed)
            if detail:
                sides += _record(answers[key], detail)
            sides += "</div>"
        panels.append(
            f"<article><h2>{escape(_name(name))}</h2>"
            f'<div class="sides">{sides}</div></article>'
        )
    page += '<section id="compare"><h2>Task-by-task comparison</h2>'
    page += _table(
        [
            "Prompt",
            "Text",
            "Rule route",
            "Exact legacy",
            "20B status",
            "Pre-fit equations",
        ],
        rows,
    )
    page += "</section>" + "".join(panels) + "</main></html>"
    out = root / "REPORT.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(page)
    tmp.replace(out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.ROOT)
    cli.add_argument("--folder", type=Path, default=trial.REWRITES)
    cli.add_argument("--reference", type=Path, default=REFERENCE)
    cli.add_argument("--pending", action="store_true")
    args = cli.parse_args()
    if not args.pending:
        analysis.score(args.root, args.folder)
    print(render(args.root, args.folder, args.reference, pending=args.pending))
