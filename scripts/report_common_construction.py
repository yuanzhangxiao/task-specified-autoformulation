"""Display the frozen input decisions, equations and matched validation curves."""

from __future__ import annotations

import argparse
import json
from base64 import b64encode
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import common_admission as gates
from scripts import report_automatic_construction as plots
from scripts import run_automatic_construction as base
from scripts import run_common_construction as run
from scripts.report_automatic_construction import _number as number
from scripts.report_t2_meal_revision_policy import _table as table


def _details(title, obj):
    return (
        f"<details><summary>{escape(title)}</summary>"
        f"<pre>{escape(json.dumps(obj, indent=2))}</pre></details>"
    )


def _contrast(root, plan, records, model, train):
    """Compare paired training changes before and after the selected edit."""
    key = model["id"]
    parent = records[key]
    form = parent["choice"]
    if form == "parent":
        return ""
    task = model["task"]
    found = parent["finding"]
    target = found["target"]
    pair = found["targets"][target]["pairs"][0]
    revised = parent["attempts"][form]
    curves = []
    contract = plan["settings"]["inputs"][task]["contract"]
    for spec, fit in [
        (plan["jobs"][key]["spec"], parent["fit"]),
        (model["spec"], revised["fit"]),
    ]:
        result = gates.replay(spec, fit, train, "train", contract)
        if result["reasons"]:
            raise ValueError("Selected training forecast changed")
        events = {e["trajectory_id"]: e for e in result["curves"]}
        a, b = events[pair["off"]], events[pair["on"]]
        if not curves:
            curves.append(np.subtract(b["observed"][target], a["observed"][target]))
        curves.append(np.subtract(b["predicted"][target], a["predicted"][target]))
    fig = Figure(figsize=(9, 2.9), layout="constrained")
    axis = fig.subplots()
    for y, label, color, style in zip(
        curves,
        ["Observed", "Parent", "Revised"],
        ["#173447", "#c65919", "#00766c"],
        ["-", "-.", "--"],
        strict=True,
    ):
        axis.plot(a["time"], y, label=label, color=color, ls=style, lw=2)
    axis.axvline(pair["peak_time"], color="#8ea9b1", lw=1)
    axis.spines[:].set_visible(False)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(frameon=False)
    axis.set(xlabel="Time (min)", ylabel="Insulin difference (pmol/L)")
    image = root / "insulin-pair.png"
    fig.savefig(image, dpi=150)
    payload = b64encode(image.read_bytes()).decode()
    body = f"""<h3>One matched training intervention</h3>
    <p>{escape(pair["on"])} minus {escape(pair["off"])}. At minute {pair["peak_time"]:g}
    the measured difference was {pair["observed"]:.3f} pmol/L. The supplied
    {escape(" and ".join(pair["changed_auxiliaries"]))} trajectories also changed.
    None of the four validation events tests an infusion.</p>
    <div class="scroll"><img alt="Matched training insulin differences"
    src="data:image/png;base64,{payload}"></div>"""
    rows = [
        ["Parent", number(pair["predicted"]), number(pair["rmse"]), "Missing input"]
    ]
    for name, item in parent["attempts"].items():
        audit = item["audit"]
        check = audit.get("targets", {}).get(target, {}).get("pairs", [{}])[0]
        rows.append(
            [
                name + (" · chosen" if name == form else ""),
                number(check.get("predicted")),
                number(check.get("rmse")),
                ", ".join(audit["reasons"]) or "Passed",
            ]
        )
    return body + table(
        ["Form", "At measured peak", "Paired RMSE", "Training decision"], rows
    )


def _ledger(task, plan, records):
    rows = []
    for key, job in plan["jobs"].items():
        if job["task"] != task:
            continue
        result = records[key]
        reasons = result.get("audit", result["initial"])["reasons"]
        why = result.get("finding", {}).get("reason", "")
        rows.append(
            [
                key,
                job["spec"]["family"],
                number(result["initial"]["nmse"]),
                result["choice"] or "excluded",
                ", ".join([s for s in [*reasons, why] if s]) or "passed",
            ]
        )
    return (
        "<details><summary>Parent fits and repair decisions</summary>"
        + table(["ID", "Parent family", "Train NMSE", "Choice", "Parent finding"], rows)
        + "</details>"
    )


def _section(root, task, plan, records, frozen, train, batch, old):
    title, targets = plots.TASKS[task]
    caps = list(map(str, plan["settings"]["limits"]))
    key = frozen["leaders"][caps[-1]][task]
    menu = plan["menus"][task]
    html = f'<section id="{task}"><h2>{title}</h2>'
    counts = menu["counts"]
    total = sum(c["generated"] for c in counts.values())
    screened = sum(c.get("screened", 0) for c in counts.values())
    html += (
        f"<p>Of {total} complete proposals, {screened} passed structural checks "
        "and produced finite initial forecasts. These counts follow the local "
        "regressions. Different parameterizations may share a mechanism.</p>"
    )
    html += _details(
        "Interpreted public requirements and assumptions",
        plan["settings"]["inputs"][task]["contract"],
    )
    html += _details("Operation applicability and pruning counts", menu)
    html += _ledger(task, plan, records)
    if key is None:
        return html + "<p>No candidate qualified. Abstained.</p></section>"
    winner = batch["models"][key]
    previous = old[task] | {"id": plots.REFERENCE}
    shortlist = [winner]
    display = [(key, "Expanded search")]
    first = frozen["leaders"][caps[0]][task]
    if first and first != key:
        display.append((first, "First 12"))
        shortlist.append(batch["models"][first])
    display.append((plots.REFERENCE, "Earlier automatic"))
    if task == "t2-easy":
        html += _contrast(root, plan, records, winner, train)
        meals = winner["features"]["validation"]["meals"]
        html += f"""<p>Mean absolute insulin peak timing error was
        {meals["peak_time_mae_min"]:g} minutes across
        {meals["meal_events"]} validation meals.</p>"""
    point = plan["jobs"][key]["preflight"].get("superposition")
    if point:
        html += (
            '<p class="warning">This family can meet the mean error goal but '
            "cannot reproduce every sample to within 1% of the training standard "
            "deviation. The training observations force at least one error of "
            f"{point['max_error_lower_bound']:.4g} in target units. "
            f"The pointwise diagnostic threshold is "
            f"{point['pointwise_tolerance']:.4g}.</p>"
        )
        html += _details("Training evidence for the error bound", point)
    if task == "cstr-easy":
        detail = winner["features"]["training"]["input_use"]["Tjf"]["sensitivity"][
            "targets"
        ]["T"]
        html += f"""<h3>Direct use and measured intermediates</h3>
        <p class="warning">The earlier temperature model used measured jacket
        temperature and concentration.
        The explicit input check excluded that solution. The alternative selected
        here has a negative
        direct jacket-feed coefficient. Holding all other signals fixed and
        clamping jacket feed at its
        initial value changes predicted temperature by at most
        {detail["peak_change"]:.5f} K across training.
        This is numerically distinguishable, with uncertain physical meaning.</p>"""
    html += "<h3>Validation trajectories</h3>" + plots._plot(
        root, task, plots._events([*shortlist, previous], targets), display
    )
    html += "<h3>Selected equations</h3>"
    for model in shortlist:
        html += plots._details(model, model is winner)
    return html + "</section>"


def render(root: Path, archive: Path = base.ROOT) -> Path:
    """Compare on identical public splits, keeping earlier results downstream."""
    batch = sealed_read(root / "scores.json")
    plan, records, frozen, train = run.verified(root)
    prior = sealed_read(archive / "scores.json")
    if (
        batch["frozen"] != frozen["artifact_sha256"]
        or batch["leaders"] != frozen["leaders"]
    ):
        raise ValueError("Training selection changed")
    old = {r["task"]: r for r in prior["rows"] if r["chosen"]}
    counts = Counter(r["task"] for r in batch["models"].values() if r["eligible"])
    rows = []
    sections = []
    for task in base.TASKS:
        if prior["validation"][task] != batch["evaluation"][task]["validation"]:
            raise ValueError("Different validation trajectories")
        values = []
        for limit in plan["settings"]["limits"]:
            choice = frozen["leaders"][str(limit)][task]
            values.extend(
                [
                    len(frozen["ordered"][str(limit)][task]),
                    number(batch["models"].get(choice, {}).get("validation_nmse")),
                ]
            )
        rows.append(
            [
                plots.TASKS[task][0],
                number(old[task]["validation_nmse"]),
                *values,
                counts[task],
            ]
        )
        sections.append(
            _section(root, task, plan, records, frozen, train[task], batch, old)
        )
    menu = table(
        ["Operation", "Implemented scope"], list(plan["settings"]["operators"].items())
    )
    scores = table(
        [
            "Task",
            "Earlier automatic",
            "Pass / 12",
            "NMSE at 12",
            "Pass / 24",
            "NMSE at 24",
            "Independent checks passed",
        ],
        rows,
    )
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>One equation search across four public tasks</title>
    <style>{plots.STYLE}</style>
    <main><header>Phase C · December 12, 2026 · Development only</header>
    <h1>One equation search across four public tasks</h1>
    <p class="lead">The first 12 candidates per task and the expanded search were
    both ranked on training observations.
    Validation was opened after both choices were locked. The earlier automatic
    search allowed missing external inputs.</p>
    {scores}
    <p>NMSE is the validation error of the training choice. Smaller is better.
    Equal weights for events and targets, training variance per target, initial
    point excluded.
    Counts use one representative per passing parent after repair. The last column
    counts representatives
    passing a separate check against the earlier profiles and a successful
    validation replay.
    Those checks establish specific mathematical properties. They cannot establish
    a unique physical mechanism.</p>
    <nav>{"".join(f'<a href="#{t}">{v[0]}</a>' for t, v in plots.TASKS.items())}</nav>
    <h2>Which choices are automatic?</h2>
    <p>Handwritten rules interpret controlled descriptions, roles and units. No LLM
    or reviewed mechanism files entered search.
    The mathematical assumptions below are fixed in code. Each free differential
    target can try the same replacement operations.
    A closed balance requires a joint law. A declared additive total retains its
    measured component.</p>
    {menu}
    <p>Each parent received two starts and at most 1,000 joint evaluations. For one
    missing input,
    the algorithm ranks measurable differences by unexplained training error, tries
    up to three edits with old
    coefficients fixed, and allows 100 evaluations each. It can decline every edit.
    All required inputs must
    reach a target and have an effect distinguishable on two integration grids. A
    single-event input also has to
    reproduce a matched observation. Test data remained closed.</p>
    {"".join(sections)}
    <footer>Training decision digest {frozen["artifact_sha256"]}</footer>
    </main></html>"""
    path = root / "REPORT.html"
    path.write_text(html)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.ROOT)
    print(render(parser.parse_args().root))
