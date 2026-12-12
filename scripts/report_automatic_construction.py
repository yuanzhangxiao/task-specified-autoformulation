"""Display sealed development scores without rerunning search or reading any dataset."""

from __future__ import annotations

import argparse
import json
import re
from base64 import b64encode
from html import escape
from math import isfinite
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_t2_meal_revision_policy import _table

DEFAULT = Path("output/automatic-construction-20261212")
REFERENCE = "__historical__"
TASKS = {
    "t2-easy": ("T2-easy", ("Gp", "I", "U")),
    "cstr-easy": ("CSTR-easy", ("T",)),
    "cstr-hard": ("CSTR-hard", ("T",)),
    "basin": ("Coupled basins", ("h_down",)),
}
UNITS = {
    "Gp": "Glucose (mg/kg)",
    "I": "Insulin (pmol/L)",
    "U": "Disposal\n(mg/kg/min)",
    "T": "Temperature (K)",
    "h_down": "Depth (m)",
}
LIMITS = {
    "t2-easy": (
        "Look for the meal response in glucose and the delayed effect of insulin "
        "on disposal. A pathway can be present even when its effect is too small "
        "or its direction changes. Average error can hide a missed insulin peak."
    ),
    "cstr-easy": (
        "Concentration and jacket temperature are supplied. Even a close temperature "
        "forecast leaves open how much heat each physical process contributes."
    ),
    "cstr-hard": (
        "Concentration and jacket temperature are hidden. These temperature traces "
        "alone cannot validate an interpretation of a fitted memory as a specific "
        "physical state."
    ),
    "basin": (
        "Only downstream depth is scored. The upstream depth after initialization "
        "and the internal transfer remain unobserved. Check volume balance before "
        "interpreting a close match as evidence for the discharge law."
    ),
}
STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:#173447;
font:16px/1.5 system-ui,sans-serif}main{margin:auto;max-width:1220px;
padding:clamp(16px,4vw,50px);background:white}h1,h2{line-height:1.16;
letter-spacing:-.03em;margin:.35em 0}h1{font-size:clamp(30px,4vw,42px)}
h3{margin:1.4em 0 .4em}p{max-width:96ch;margin:.6em 0}
header,nav a,summary{color:#00675f;font-weight:650}
header,nav{font-size:14px}nav a{display:inline-block;margin:.5em 1.2em .4em 0}
section,footer{border-top:1px solid #a7c0c2;margin-top:2em;padding-top:1em}
table{width:100%;border-collapse:collapse;font-size:14px;
font-variant-numeric:tabular-nums}td,th{text-align:right;padding:8px;
border-bottom:1px solid #d9e4e5}th{background:#eaf3f3}td:first-child,
th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
td:first-child{font-weight:600}.scroll{overflow:auto;margin:1em 0}
summary{cursor:pointer;overflow-wrap:anywhere}details{margin:.6em 0;
padding:.65em 1em;border-left:3px solid #aaccc9;background:#f5f9fa}
pre{font:14px/1.65 monospace;white-space:pre-wrap;overflow-wrap:anywhere}
img{display:block;width:100%;min-width:750px}
footer,.caption{font-size:14px;color:#445f6f;overflow-wrap:anywhere}
.warning{color:#87310b;padding:12px;background:#fff5ed;
border-left:4px solid #d16a38}.lead{font-size:19px}
@media print{img{min-width:0}table,img,pre{break-inside:avoid}}
"""


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.6g}"


def _comparison(row: dict | None) -> str:
    """Use the unrounded scores to distinguish a win from a near match."""
    if row is None or row["validation_nmse"] is None:
        return "—"
    value = row["validation_nmse"]
    ref = row["reference_nmse"]
    if not row["eligible"]:
        result = "Diagnostic only"
    elif value < ref:
        result = "Better"
    elif value == ref:
        result = "Equal"
    elif row["matched"]:
        result = "Within +10%"
    else:
        result = "Above +10%"
    return f"{result} · {value / ref:.5g}\N{MULTIPLICATION SIGN}"


def _events(rows: list[dict], targets: tuple[str, ...]) -> dict:
    """Refuse non-validation samples and mismatched forecasts even in hidden rows."""
    result = {}
    for row in rows:
        curves = row["curves"]
        if not curves and row["validation_nmse"] is None:
            continue
        events = {c["trajectory_id"]: c for c in curves}
        if not events or len(events) != len(curves):
            raise ValueError("Missing or duplicate validation events")
        for name, curve in events.items():
            if not re.fullmatch(r"val_\d+", name):
                raise ValueError("Expected validation event IDs only")
            t = np.asarray(curve["time"], dtype=float)
            if (
                t.ndim != 1
                or t.size < 2
                or not np.isfinite(t).all()
                or not (np.diff(t) > 0).all()
            ):
                raise ValueError("Invalid time grid")
            for block in ("observed", "predicted"):
                series = curve[block]
                if set(series) != set(targets) or any(
                    np.shape(y) != t.shape or not np.isfinite(y).all()
                    for y in series.values()
                ):
                    raise ValueError("Invalid forecast series")
        if result:
            base = next(iter(result.values()))
            if events.keys() != base.keys() or any(
                r[k] != base[name][k]
                for name, r in events.items()
                for k in ("time", "observed")
            ):
                raise ValueError("Unmatched validation events or observations")
        result[row["id"]] = events
    return result


def _plot(root: Path, task: str, events: dict, display: list[tuple[str, str]]) -> str:
    """Overlay the training pick and retrospective comparison on identical axes."""
    if not display:
        return "<p>No validation forecast available.</p>"
    title, targets = TASKS[task]
    base = events[display[0][0]]
    n = 2 * len(targets)
    fig = Figure(figsize=(max(7, 3 * len(base)), 2.1 * n + 0.45), layout="constrained")
    axes = fig.subplots(n, len(base), squeeze=False, sharex="col", sharey="row")
    styles = [("#00766c", "--"), ("#cc531d", "-."), ("#8a50a1", ":")]
    legend = {}
    for col, name in enumerate(sorted(base)):
        t = base[name]["time"]
        for j in range(n):
            ax = axes[j, col]
            error = j % 2 == 1
            target = targets[j // 2]
            y = np.asarray(base[name]["observed"][target])
            if error:
                ax.axhline(0, color="#213852", lw=0.8)
            else:
                (legend["Observed"],) = ax.plot(t, y, color="#213852", lw=2.8)
            for i, (key, label) in enumerate(display):
                pred = np.asarray(events[key][name]["predicted"][target])
                color, style = styles[-1] if key == REFERENCE else styles[i]
                (legend[label],) = ax.plot(
                    t, pred - y if error else pred, color=color, ls=style, lw=1.7
                )
            if not col:
                ax.set_ylabel(f"{target} error" if error else UNITS[target])
            if not j:
                ax.set_title(name, size=10, loc="left")
            if j == n - 1:
                ax.set_xlabel("Time" if target == "T" else "Time (min)", size=9)
            ax.set_xlim(t[0], t[-1])
            ax.grid(axis="y", color="#d8e4e5", lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelsize=8)
            ax.spines[:].set_visible(False)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.legend(
        list(legend.values()),
        list(legend),
        loc="outside upper center",
        ncols=len(legend) if len(base) > 2 else min(2, len(legend)),
        frameon=False,
        fontsize=9,
    )
    file = root / f"{task}-validation.png"
    fig.savefig(file, dpi=155)
    fig.clear()
    data = b64encode(file.read_bytes()).decode("ascii")
    alt = f"{title} validation forecasts for {', '.join(sorted(base))}"
    rmse = []
    for key, label in display:
        per_target = []
        for target in targets:
            errors = [
                np.subtract(c["predicted"][target], c["observed"][target])[1:]
                for c in events[key].values()
            ]
            per_target.append(
                _number(np.sqrt(np.mean([np.mean(e**2) for e in errors])))
            )
        rmse.append([label, *per_target])
    return (
        f'<div class="scroll"><img alt="{alt}" src="data:image/png;base64,{data}">'
        "</div><p class='caption'>Each error panel shows forecast minus observation."
        "</p><p><b>Validation RMSE in physical units</b></p><p class='caption'>"
        "Each event has equal weight and the initial sample is excluded.</p>"
        + _table(["Forecast", *(UNITS[t] for t in targets)], rmse)
    )


def _eligibility(row: dict) -> str:
    status = "Forecast eligible" if row["eligible"] else "Ineligible · " + row["status"]
    if row.get("strict_pointwise_excluded"):
        status += " · Fails pointwise rule"
    return status


def _details(row: dict, show: bool) -> str:
    """Keep the original equation text separate from the fitted parameter vector."""
    spec = row["spec"]
    graph, formula = spec["graph"], spec["formula"]
    lines = []
    for name, rhs in formula["equations"].items():
        dynamic = graph["variable_types"][name] == "differential"
        lhs = f"d{name}/dt" if dynamic else name
        lines.append(f"{lhs} = {rhs}")
    for name, rule in graph["initializers"].items():
        if rule["mode"] == "observed_initial":
            expr = f"observed {rule['channel']} at time zero"
        else:
            expr = formula["initializers"][name]
        lines.append(f"{name}(0) = {expr}")
    expression = re.sub(
        r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b",
        lambda m: f"{float(m[0]):.5g}",
        "\n".join(lines),
    )
    raw = {
        "equations": formula["equations"],
        "initializers": formula["initializers"],
        "initial_dependencies": graph["initializers"],
        "fitted_parameters": row["parameters"],
    }
    if row["parameters"]:
        coefficients = "    ".join(
            f"{n} = {v:.5g}" for n, v in row["parameters"].items()
        )
        expression += "\n\n" + coefficients
    notes = {"construction": spec.get("evidence"), "checks": row["features"]}
    reasons = " · ".join(row["reasons"])
    return (
        f"<details{' open' if show else ''}><summary>{escape(row['id'])} · "
        f"{escape(row['family'])} · {escape(_eligibility(row))}</summary>"
        f"<p>{escape(reasons)}</p><pre>{escape(expression)}</pre>"
        "<details><summary>Full precision equations and fitted coefficients</summary>"
        f"<pre>{escape(json.dumps(raw, indent=2))}</pre></details>"
        "<details><summary>Construction evidence and checks</summary>"
        f"<pre>{escape(json.dumps(notes, indent=2))}</pre></details></details>"
    )


def _pointwise_note(rows: list[dict]) -> str:
    """Keep a proof of pointwise failure separate from an average-error comparison."""
    excluded = [r for r in rows if r.get("strict_pointwise_excluded")]
    if not excluded:
        return ""
    row = next((r for r in excluded if r["chosen"]), excluded[0])
    scope = ", including the training leader" if row["chosen"] else ""
    verb = "fails" if len(excluded) == 1 else "fail"
    text = (
        f"<strong>{len(excluded)} of {len(rows)} candidates {verb} the earlier "
        f"pointwise rule{scope}.</strong> No choice of coefficients for those "
        "structures can reproduce every training sample within 0.01 training "
        "standard deviations. Average forecast scores are reported separately."
    )
    pre = row["features"].get("before_fit", {})
    witness = pre.get("superposition")
    if witness:
        target, bound = witness["target"], witness["max_error_lower_bound"]
    else:
        gaps = pre.get("histories", {}).get("largest_gaps", {})
        gap = next(
            (
                (k, v)
                for k, v in gaps.items()
                if v["minimum_max_error"] > v["pointwise_tolerance"]
            ),
            None,
        )
        if gap is None:
            return f"<p class='warning'>{text}</p>"
        target, witness = gap
        bound = witness["minimum_max_error"]
    unit = UNITS[target].split("(")[-1].rstrip(")")
    text += (
        f" For {escape(row['id'])} at time {_number(witness['time'])}, the lower "
        f"bound on the largest {escape(target)} error across {len(witness['events'])} "
        f"training events is {bound:.4g} {unit}. The tolerance is "
        f"{witness['pointwise_tolerance']:.4g} {unit}."
    )
    return f"<p class='warning'>{text}</p>"


def _leader_note(row: dict) -> str:
    """Explain observed forecast differences in the units of the task."""
    features = row["features"].get("validation", {})
    previous = features.get("earlier_automatic_nmse")
    if previous is not None:
        ratio = row["validation_nmse"] / previous
        return (
            "<p>The main CSTR-easy reference used human assistance. The earlier "
            f"automatic search reached {_number(previous)} validation NMSE. The "
            f"training leader achieved {ratio:.2%} of that error.</p>"
        )
    meals = features.get("meals", {})
    if meals.get("peak_time_mae_min") is None:
        return ""
    timing = []
    for event, measures in sorted(features["by_event"].items()):
        delta = measures["peak_time_error_min"]
        if delta is not None:
            direction = "early" if delta < 0 else "late"
            label = f"{abs(delta):g} min {direction}" if delta else "on time"
            timing.append(f"{escape(event)} ({label})")
    text = (
        "The training leader's mean absolute timing error for the largest "
        f"insulin peak after the first meal was {meals['peak_time_mae_min']:.3g} "
        f"minutes across {len(timing)} validation events. " + ", ".join(timing) + "."
    )
    dips = features.get("insulin_dips", {})
    if dips:
        actual = {k for k, v in dips.items() if v["observed"]}
        predicted = {k for k, v in dips.items() if v["predicted"]}
        text += (
            f" It reproduced {len(actual & predicted)} of {len(actual)} observed "
            f"dips and predicted {len(predicted - actual)} additional dips. A dip "
            "falls more than 1 pmol/L below both the initial observed insulin "
            "and the resting level estimated from training."
        )
    return f"<p>{text}</p>"


def _paired_scores(leader: dict, checks: dict) -> str:
    """Show event differences without changing which candidate is highlighted."""
    pairs = checks.get("by_event", {})
    if not pairs:
        return ""
    n = sum(v["selected"] < v["historical"] for v in pairs.values())
    detail = (
        f"<p>The training leader had lower error on <b>{n} of {len(pairs)}</b> "
        "validation events.</p>"
        + _table(
            ["Validation NMSE", *sorted(pairs)],
            [
                [label, *(_number(pairs[k][source]) for k in sorted(pairs))]
                for label, source in (
                    ("Training leader", "selected"),
                    ("Historical reference", "historical"),
                )
            ],
        )
    )
    contrasts = checks.get("ignored_input_pairs", [])
    for driver in sorted({p["driver"] for p in contrasts}):
        selected = [p for p in contrasts if p["driver"] == driver]
        aux = sorted({name for p in selected for name in p["changed_auxiliaries"]})
        note = ""
        if driver == "insulin_pmol_per_kg_min":
            note = (
                "<p class='warning'>No validation meal tests administered insulin. "
                "The fitted equations miss the insulin rise in the training pair "
                "below. They cannot evaluate a change in insulin dose with the "
                "other supplied signals fixed.</p>"
            )
        elif driver == "Tjf":
            note = (
                "<p>These forecasts use measured jacket temperature. A change in "
                "jacket-feed temperature can therefore appear in the forecast "
                "through the supplied measurements.</p>"
            )
        detail += (
            "<h3>Training contrasts for an omitted input</h3>"
            + note
            + "<p>The model has no explicit path from <code>"
            + escape(driver)
            + "</code>. Each pair starts at matching observed values and differs "
            "in only this external input. Supplied trajectories that also change "
            "include "
            + escape(", ".join(aux) or "none")
            + ".</p>"
            + _table(
                [
                    "Training pair",
                    "Target",
                    "Time of largest observed difference",
                    "Observed difference",
                    "Predicted difference",
                ],
                [
                    [
                        f"{pair['to']} minus {pair['from']}",
                        key,
                        _number(v["time"]),
                        _number(v["observed"]),
                        _number(v["predicted"]),
                    ]
                    for pair in selected
                    for key, v in pair["targets"].items()
                ],
            )
        )
    if "historical_meals" in checks:
        measures = {
            "peak_time_mae_min": "Peak time (min)",
            "rise_mae": "Rise (pmol/L)",
            "late_change_mae": "Final hour change (pmol/L)",
            "end_level_mae": "End level (pmol/L)",
        }
        detail += _table(
            ["Insulin MAE on meal events", *measures.values()],
            [
                [label, *(_number(metrics[k]) for k in measures)]
                for label, metrics in (
                    ("Training leader", leader["features"]["validation"]["meals"]),
                    ("Historical reference", checks["historical_meals"]),
                )
            ],
        )
    if "sixteen_substep_nmse" in checks:
        detail += (
            "<p class='caption'>With the same fitted coefficients and 16 integration "
            "substeps per interval, the training leader's validation NMSE was "
            f"{_number(checks['sixteen_substep_nmse'])}.</p>"
        )
    return detail


def _section(
    root: Path, task: str, rows: list[dict], summary: list, overlays: dict
) -> str:
    name, targets = TASKS[task]
    if (
        len({r["id"] for r in rows}) != len(rows)
        or sum(r["chosen"] for r in rows) > 1
        or len({r["reference_nmse"] for r in rows}) > 1
        or any(
            not isfinite(r["reference_nmse"]) or r["reference_nmse"] <= 0 for r in rows
        )
    ):
        raise ValueError("Inconsistent nominees, training choice or reference")
    for row in rows:
        loss = row["validation_nmse"]
        if loss is not None and (not isfinite(loss) or loss < 0):
            raise ValueError("Invalid validation NMSE")
        if row["eligible"] and (
            loss is None or row["matched"] != (loss <= 1.1 * row["reference_nmse"])
        ):
            raise ValueError("Eligible forecast has inconsistent reference comparison")
    forecasts = list(rows)
    reference = overlays.get("curves", {}).get(task)
    if reference is not None:
        if any(r["id"] == REFERENCE for r in rows):
            raise ValueError("Reserved reference identifier")
        forecasts.append(
            {
                "id": REFERENCE,
                "validation_nmse": rows[0]["reference_nmse"],
                "curves": reference,
            }
        )
    events = _events(forecasts, targets)
    leader = next((r for r in rows if r["chosen"]), None)
    scored = sorted(
        (r for r in rows if r["validation_nmse"] is not None),
        key=lambda r: (r["validation_nmse"], r["id"]),
    )
    best = next((r for r in scored if r["eligible"]), None)
    summary.append(
        [
            name,
            f"{sum(r['eligible'] for r in rows)}/{len(rows)}",
            _number(rows[0]["reference_nmse"]),
            _number(leader["validation_nmse"] if leader else None),
            _comparison(leader),
            _number(best["validation_nmse"] if best else None),
            _comparison(best),
        ]
    )
    body = [f"<section id='{task}'><h2>{name}</h2>", _pointwise_note(rows)]
    display = []
    if leader:
        label = "Training leader"
        if not leader["eligible"]:
            label += " (diagnostic only)"
        body.append(f"<p><b>{label}</b> · {escape(leader['id'])}</p>")
        if leader["id"] in events:
            display.append((leader["id"], label))
    if not leader or not leader["eligible"]:
        body.append("<p class='warning'>No eligible training recommendation.</p>")
    if best is None:
        body.append("<p class='warning'>No eligible validation forecast.</p>")
    other = best or (scored[0] if scored else None)
    if other and other is not leader:
        label = (
            "Best eligible in hindsight" if best else "Lowest error (diagnostic only)"
        )
        body.append(f"<p><b>{label}</b> · {escape(other['id'])}</p>")
        display.append((other["id"], label))
    elif best:
        body.append("<p>The training leader also had the lowest eligible error.</p>")
    if leader:
        body.append(_leader_note(leader))
    if reference is not None:
        display.append((REFERENCE, "Historical reference"))
    body.append(_plot(root, task, events, display))
    if leader:
        body.append(_paired_scores(leader, overlays.get("checks", {}).get(task, {})))
    body.append(f"<p>{LIMITS[task]}</p>")
    body.append(
        _table(
            [
                "Nominee",
                "Family",
                "Training NMSE",
                "Validation NMSE",
                *(f"{t} NMSE (val)" for t in targets if len(targets) > 1),
                "Reference comparison",
                "Eligibility or reason",
            ],
            [
                [
                    r["id"],
                    r["family"],
                    _number(r["training_nmse"]),
                    _number(r["validation_nmse"]),
                    *(
                        _number(r["per_target_nmse"].get(t))
                        for t in targets
                        if len(targets) > 1
                    ),
                    _comparison(r),
                    _eligibility(r)
                    + (" · " + " · ".join(r["reasons"]) if r["reasons"] else ""),
                ]
                for r in rows
            ],
        )
    )
    body.append(
        "<h3>Equations and checks</h3><p class='caption'>Displayed constants "
        "are rounded to five significant digits. Expand a model for exact "
        "expressions and fitted parameters.</p>"
    )
    body.extend(_details(r, r is leader or r is other) for r in rows)
    return "".join(body) + "</section>"


def render(root: Path, overlays: Path | None = None) -> Path:
    """Render every nominee from one sealed set of development scores."""
    scores = sealed_read(root / "scores.json")
    rows = scores["rows"]
    if (
        scores.get("test_data_opened", False)
        or not scores["frozen_sha256"]
        or not rows
        or any(r["task"] not in TASKS for r in rows)
    ):
        raise ValueError("Expected frozen public development scores")
    tasks = {task: [r for r in rows if r["task"] == task] for task in TASKS}
    tasks = {task: group for task, group in tasks.items() if group}
    archive, credit = {}, ""
    if overlays is not None:
        archive = sealed_read(overlays)
        reference = archive["curves"]
        if (
            archive["scores_sha256"] != scores["artifact_sha256"]
            or archive.get("test_data_opened", False)
            or reference.keys() != tasks.keys()
            or not all(reference.values())
        ):
            raise ValueError("Historical overlays must match this score record")
        credit = f"<br>Historical forecasts · {archive['artifact_sha256']}"
    missing = ", ".join(name for k, (name, _) in TASKS.items() if k not in tasks)
    omission = (
        f"<p class='warning'>No nominees recorded for {missing}. The summary "
        "covers only the tasks shown below.</p>"
        if missing
        else ""
    )
    summary = []
    sections = "".join(_section(root, k, v, summary, archive) for k, v in tasks.items())
    nav = "".join(f"<a href='#{k}'>{TASKS[k][0]}</a>" for k in tasks)
    table = _table(
        [
            "Task",
            "Forecast eligible",
            "Reference",
            "Training leader",
            "Leader vs ref.",
            "Best eligible",
            "Best vs ref.",
        ],
        summary,
    )
    hits = [r for r in rows if r["eligible"] and r["matched"]]
    wins = sum(r["chosen"] and r["validation_nmse"] < r["reference_nmse"] for r in hits)
    conflicts = [
        TASKS[r["task"]][0]
        for r in hits
        if r["chosen"] and r.get("strict_pointwise_excluded")
    ]
    warning = (
        "<p class='warning'><b>Forecast match only.</b> The earlier pointwise "
        "rule excludes the training choice despite its average accuracy "
        f"on {', '.join(conflicts)}.</p>"
        if conflicts
        else ""
    )
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Automatic construction · Validation forecasts</title>
<style>{STYLE}</style><main><header>PHASE C &nbsp; / &nbsp; DEVELOPMENT</header>
<h1>Automatic construction from scratch</h1>
<p class="lead">The training leader beat the forecast reference on <b>{wins}</b>
of {len(tasks)} tasks. Counting matches within 10%, the training choice reached
<b>{sum(r["chosen"] for r in hits)}/{len(tasks)}</b> and the full set of
eligible candidates reached <b>{len({r["task"] for r in hits})}/{len(tasks)}</b>.</p>
{warning}{omission}<nav>{nav}</nav><h2>Validation NMSE</h2>{table}
<p>Lower is better. Ratios divide validation NMSE by the historical reference.
“Better” means strictly lower error. A match allows up to 10% higher error.
Diagnostic forecasts never count toward either total.</p>
<p>Training determined the candidates, coefficients and leader before validation.
The best eligible result in hindsight measures what the search generated.
It cannot replace the training choice. Eligibility refers to this forecast
comparison. No scientific pass is inferred from any of these scores.</p>
{sections}<footer>Development validation only. No test scores.
<br>Frozen training record · {escape(scores["frozen_sha256"])}
<br>Score record · {scores["artifact_sha256"]}{credit}</footer></main></html>"""
    path = root / "REPORT.html"
    path.write_text(report, encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--overlays", type=Path, help="Sealed historical forecasts")
    args = parser.parse_args()
    print(render(args.root, args.overlays))
