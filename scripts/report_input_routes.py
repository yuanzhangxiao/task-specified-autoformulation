"""Render the locked portfolio, abstentions and validation diagnostics offline."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import report_automatic_construction as layout
from scripts import report_common_construction as shared
from scripts import run_automatic_construction as base
from scripts import run_common_construction as run
from scripts.report_automatic_construction import _number as num
from scripts.report_t2_meal_revision_policy import _table as table

# Display only. Search, fitting and evaluation receive no labels from this file.
LABELS = {
    "basin": "Coupled basins",
    "cstr-hard": "CSTR-hard",
    "cstr-easy": "CSTR-easy",
    "t2-easy": "T2-easy",
}


def title(name):
    """Short display name for a release directory."""
    if name in LABELS:
        return LABELS[name]
    text = (
        name.removeprefix("phase_c_")
        .removesuffix("_v1")
        .removesuffix("_rates")
        .removesuffix("_reset")
    )
    return (
        text.replace("dalla_man_", "")
        .replace("_canonical_named", "")
        .replace("_named", "")
        .replace(
            "alien_device_unknown_device_mechanism_canonical_functional", "Alien device"
        )
        .replace("detention_coupled_noise1", "Coupled basins, noise 1")
        .replace("t1_", "T1-")
        .replace("t2_", "T2-")
        .replace("_", " ")
    )


def _chart(
    root: Path, label: str, forecasts: list[tuple[str, list]], names: list[str]
) -> str:
    """Each column is a validation event. Show errors even for overlapping curves."""
    main = forecasts[0][1]
    if not main:
        return "<p>No resolved forecast.</p>"
    figures = []
    colors = ["#087b70", "#b8541d", "#675a9e"]
    for offset in range(0, len(main), 4):
        events = main[offset : offset + 4]
        fig = Figure(figsize=(11, 3.6 * len(names) + 0.55), layout="constrained")
        axes = fig.subplots(
            2 * len(names),
            len(events),
            squeeze=False,
            gridspec_kw={"height_ratios": [2, 1] * len(names)},
        )
        handles = {}
        for col, event in enumerate(events):
            t = event["time"]
            for i, name in enumerate(names):
                ax, err = axes[2 * i : 2 * i + 2, col]
                y = np.array(event["observed"][name])
                (handles["Measured"],) = ax.plot(t, y, lw=2, color="#19364b")
                err.axhline(0, color="#b3c3c6", lw=0.9)
                for j, (legend, curves) in enumerate(forecasts):
                    if not curves:
                        continue
                    trace = curves[offset + col]
                    if (
                        trace["observed"] != event["observed"]
                        or trace["trajectory_id"] != event["trajectory_id"]
                    ):
                        raise ValueError("Unmatched validation curves")
                    p = np.array(trace["predicted"][name])
                    (handles[legend],) = ax.plot(
                        t, p, ls=["--", ":", "-."][j], color=colors[j], lw=1.6
                    )
                    err.plot(t, p - y, color=colors[j], lw=1.2)
                if not i:
                    ax.set_title(event["trajectory_id"], fontsize=10)
                if not col:
                    ax.set_ylabel(name)
                    err.set_ylabel("Error")
                if i == len(names) - 1:
                    err.set_xlabel("Time")
                for pane in (ax, err):
                    pane.set_xlim(t[0], t[-1])
                    pane.tick_params(length=0, labelsize=8)
                    pane.spines[:].set_visible(False)
                    pane.yaxis.set_major_locator(MaxNLocator(nbins=4))
                    pane.grid(axis="y", alpha=0.28)
                    pane.ticklabel_format(useOffset=False)
        fig.legend(
            handles.values(),
            handles.keys(),
            loc="outside upper center",
            ncols=len(handles),
            frameon=False,
            fontsize=9,
        )
        path = root / f"{label}-{offset}.png"
        fig.savefig(path, dpi=138)
        fig.clear()
        figures.append(
            f'<div class="scroll"><img alt="Forecasts for {escape(label)}" '
            f'src="data:image/png;base64,{b64encode(path.read_bytes()).decode()}"></div>'
        )
    return "".join(figures)


def _diagnosis(key, result, candidate, scores, root):
    """Trace why a parent was revised and how alternatives differed."""
    spec = candidate["spec"]
    info = spec.get("revision")
    if not info:
        return ""
    find = result["finding"]
    output = find["target"]
    driver = find["driver"]
    items = []
    if info["form"] != "observed_intermediate":
        for name, audit in [
            ("Parent", find),
            *((n, a["audit"]) for n, a in result["attempts"].items()),
        ]:
            for p in audit.get("targets", {}).get(output, {}).get("pairs", []):
                items.append(
                    [
                        name,
                        p["on"] + " minus " + p["off"],
                        num(p["peak_time"]),
                        num(p["observed"]),
                        num(p["predicted"]),
                        num(p["rmse"]),
                    ]
                )
        return (
            f"<h3>Training pairs</h3><p>Input {escape(driver)} was missing. "
            f"Largest unexplained standardized change in {escape(output)}. "
            "Time of greatest measured difference. Auxiliaries may vary.</p>"
            + table(
                ["Form", "Events", "Time", "Measured", "Predicted", "Paired RMSE"],
                items,
            )
        )
    main = scores["models"][key]
    case = scores["cases"][candidate["task"]]
    control = case["without_intermediate"]
    aux = info["observed"]
    extra = main["intermediate"]
    for trial in result["attempts"].values():
        p, a = trial["proposal"], trial["audit"]
        items.append(
            [
                p["observed"],
                p["feedback"] or "—",
                "Differences" if p["differences"] else "Levels",
                num(p.get("increment_mse")),
                num(p.get("without_driver_mse")),
                num(a.get("intermediate", {}).get("nmse")),
                num(a.get("nmse")),
                ", ".join(a["reasons"]) or "Passed",
            ]
        )
    effects = candidate["audit"]["input_use"][driver]["sensitivity"]["targets"][output]
    comp = candidate["audit"]["comparison"]
    count = sum(v["generated"] > 1.1 * v["supplied"] for v in comp.values())
    text = f"""<h3>How the search chose an intermediate</h3>
    <p>The target tracked the response in {len(find["pairs"])} matched training pairs.
    For each contributing measurement that changed in every pair, fit its rate with
    the omitted input and optional feedback from a predicted target. Compare with a
    regression
    excluding the input. The two increment MSE columns use leave-one-training-event-out
    predictions of measured increments. They are comparable within a measurement.
    The last two error columns use training forecasts with the new equation.</p>"""
    text += table(
        [
            "Measurement",
            "Feedback",
            "Terms",
            "With input",
            "Without input",
            "State NMSE",
            "Target NMSE",
            "Decision",
        ],
        items,
    )
    text += f"""<p>The selected equation uses the initial {escape(aux)} only.
    Erasing its subsequent validation measurements left forecasts unchanged.
    Fixing {escape(driver)} at its start changes predicted {escape(output)} by up to
    {effects["peak_change"]:.4g} on training events with other signals fixed.
    The error increased by more than 10% on {count} of {len(comp)} training events.
    The revision rule permits these increases only within 0.01 normalized RMSE.</p>"""
    variants = [["Supplied intermediate, input omitted", scores["controls"][key]]]
    if control:
        variants.append(["Explicit input, previous search", scores["models"][control]])
    variants.append(["Simulated intermediate", main])
    text += table(
        ["Validation forecast", "Target NMSE", f"{output} RMSE"],
        [[n, num(r["nmse"]), num(r.get("rmse", {}).get(output))] for n, r in variants],
    )
    text += (
        f"<h3>Validation of {escape(aux)} itself</h3><p>NMSE {num(extra.get('nmse'))}. "
    )
    text += "This error is separate from the target score.</p>"
    return text + _chart(
        root,
        "intermediate-" + key,
        [("Simulated", extra.get("curves", []))],
        [info["state"]],
    )


def _sensitivity(spec: dict, fit: dict, rows: list[dict]) -> tuple:
    """Diagnostic after selection. Never estimate new coefficients on validation."""
    scales = fit["scales"]
    targets = sorted(scales)
    observed = solver._rows(rows, "val")
    supplied = set().union(*spec["graph"]["sources"].values())
    active = sorted(supplied.intersection(observed[0].auxiliaries))

    def error(events, steps):
        m = solver._Rollout(spec["graph"], spec["formula"], targets, steps)
        try:
            values = m.run(
                [m.record(row) for row in events],
                [fit["parameters"][p] for p in m.parameters],
            )
        except ArithmeticError:
            return None
        return float(
            np.mean(
                [
                    np.mean(((y[i, 1:] - event.targets[name][1:]) / scales[name]) ** 2)
                    for (y, _), event in zip(values, observed, strict=True)
                    for i, name in enumerate(targets)
                ]
            )
        )

    finer = error(observed, 16)
    if not active:
        return "None", num(finer), "—"
    clamped = [
        row.model_copy(
            update={
                "auxiliaries": {
                    n: (v[0],) * len(row.time) for n, v in row.auxiliaries.items()
                }
            }
        )
        for row in observed
    ]
    return ", ".join(active), num(finer), num(error(clamped, 4))


def render(root: Path) -> Path:
    scores = sealed_read(root / "scores.json")
    plan, records, frozen, _ = run.verified(root, suite=True)
    if scores["frozen"] != frozen["artifact_sha256"]:
        raise ValueError("Training decision changed")
    settings = plan["settings"]
    sections, entries, nav = [], [], []
    sensitivity = []
    for task, case in scores["cases"].items():
        key = case["winner"]
        name = escape(title(task))
        item = settings["inputs"][task]["contract"]
        model = scores["models"].get(key, {})
        nav.append(f'<a href="#{escape(task)}">{name}</a>')
        text = f'<section id="{escape(task)}"><h2>{name}</h2>'
        text += shared._details("Public obligations and assumptions", item)
        text += shared._details("Search and exclusion counts", plan["menus"][task])
        text += shared._ledger(task, plan, records)
        if not key:
            entries.append([name, case["fits"], 0, "—", "—", "—", "Abstained"])
            sections.append(text + "<p>No eligible model.</p></section>")
            continue
        result = records[key]
        candidate = run.selected(plan["jobs"][key], result) | {"task": task}
        spec, fit, audit = candidate["spec"], candidate["fit"], candidate["audit"]
        status = model["profile"]["status"]
        val = base.events(base.PUBLIC / settings["releases"][task], "val")
        if content_hash(val) != case["validation"]:
            raise ValueError("Validation events changed since scoring")
        sensitivity.append([name, num(model["nmse"]), *_sensitivity(spec, fit, val)])
        entries.append(
            [
                name,
                case["fits"],
                case["qualified"],
                num(audit["nmse"]),
                num(model["nmse"]),
                result["choice"],
                status if not model["reasons"] else "Replay failed",
            ]
        )
        text += f"<p>Validation NMSE <b>{num(model['nmse'])}</b> "
        text += f"over {case['validation_events']} events. "
        text += f"{case['reviewed_and_replayed']} survivors passed "
        text += "the separate profile audit and validation replay.</p>"
        row = {
            "id": key,
            "spec": spec,
            "family": spec["family"],
            "parameters": fit["parameters"],
            "features": {
                "training": audit,
                "profile": model["profile"],
                "validation": model["features"],
            },
            "eligible": status == "verified" and not model["reasons"],
            "status": status,
            "reasons": model["reasons"] + model["profile"]["reasons"],
        }
        text += layout._details(row, True)
        text += _diagnosis(key, result, candidate, scores, root)
        series = [("Selected", model["curves"])]
        if key in scores["controls"]:
            series.append(("Supplied intermediate", scores["controls"][key]["curves"]))
            control = case["without_intermediate"]
            if control:
                series.append(("Previous search", scores["models"][control]["curves"]))
        text += "<h3>Validation forecasts</h3>" + _chart(
            root, key, series, item["targets"]
        )
        sections.append(text + "</section>")
    reasons = Counter(a["reason"] for a in scores["abstentions"].values())
    n = len(settings["releases"])
    passed = sum(c["winner"] is not None for c in scores["cases"].values())
    columns = [
        "Variant",
        "Parents",
        "Qualified",
        "Train NMSE",
        "Val NMSE",
        "Edit",
        "Profile",
    ]
    omitted = {k: v["reason"] for k, v in scores["abstentions"].items()}
    check = table(
        [
            "Variant",
            "Validation",
            "Ongoing auxiliaries",
            "Finer grid",
            "Fixed auxiliaries",
        ],
        sensitivity,
    )
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>From an external input to a predicted response</title>
    <style>{layout.STYLE} td{{overflow-wrap:anywhere}}
    td:first-child{{min-width:120px}}</style>
    <main><header>PHASE C · DECEMBER 12, 2026 · DEVELOPMENT DATA</header>
    <h1>From an external input to a predicted response</h1>
    <p class="lead">The search made a choice on {passed} of {n} public variants.
    It could not interpret {len(scores["abstentions"])}. Variants share data
    or mechanisms. They do not represent independent discoveries.</p>
    <p>The deterministic search started with each prompt and its training events.
    It fitted {len(records)} parents, retaining {len(scores["models"])} representatives.
    All rankings, including the alternatives without the new revision, were fixed before
    opening validation or consulting reviewed profiles. Test data stayed closed.</p>
    {table(columns, entries)}
    <p>Each score uses the training choice, scaled by training variance. Equal event
    and target weights apply after time zero. Checks cover fitted paths and
    available constraints. Physical attribution remains open.
    Plots show forecast minus measurement in each lower panel.</p>
    <nav>{"".join(nav)}</nav>
    <h2>Where the interpreter stopped</h2>
    {table(["Unsupported prompt or requirement", "Count"], sorted(reasons.items()))}
    {shared._details("Individual abstentions", omitted)}
    <h2>What do the forecasts rely on?</h2>
    <p>The finer grid uses 16 integration steps per interval instead of four.
    The final column holds all supplied auxiliary trajectories at their initial
    values while keeping external inputs and coefficients fixed. This sensitivity
    check can create unrealistic scenarios. It neither refits the model nor estimates
    performance on a harder task. All scores are validation NMSE.</p>
    {check}
    <h2>Two ways to handle a missing input</h2>
    <p>When the target response is missing, fit direct and filtered terms to
    training differences.
    When the measured response is already explained, try modeling the measurement
    from the external input. The forecast must reproduce both measurements and both
    responses. Inputs must change predictions detectably when varied in simulation.</p>
    <p>Up to 24 parent fits per variant, two starts and 1,000 evaluations per parent.
    Each nested edit receives up to 100 evaluations. Use least squares for
    intermediate equations.
    The interpreter is limited to controlled phrases. No LLM was used.</p>
    {"".join(sections)}
    <footer>Training decision {frozen["artifact_sha256"]}</footer></main></html>"""
    path = root / "REPORT.html"
    path.write_text(html)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.SUITE_ROOT)
    print(render(parser.parse_args().root))
