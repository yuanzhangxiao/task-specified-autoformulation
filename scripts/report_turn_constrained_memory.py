"""Report a sealed comparison of constrained and unconstrained memory fits."""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.plot_minimum_cost_repairs import render as plot_forecasts
from scripts.report_automatic_memory import _assessment, _equation
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.run_turn_constrained_memory import _forecast, prior


def _label(row: dict, starts: dict) -> str:
    roles = starts[row["start"]]["roles"]
    start = "Minimum-cost scalar" if "minimum" in roles else "Original scalar"
    if row["kind"] == "lag":
        return f"{start}, {row['drivers'][0]} memory"
    return start + (" refit" if row["kind"] == "scalar" else "")


def _plot_turns(path, bounds, rows, forecasts, unit):
    """Plot pairwise changes relative to each curve's own first endpoint."""
    shown = bounds[:8]
    cols = min(2, len(shown))
    nr = (len(shown) + cols - 1) // cols
    fig = Figure(figsize=(5.1 * cols, 3.2 * nr + 0.3), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(nr, cols, squeeze=False).ravel()
    labels = list(next(iter(forecasts.values())))
    colors = ("#292929", "#126b83", "#a33f51", "#427939", "#7262a4")
    line_styles = ("-", "-", "--", "-.", ":")
    for axis, c in zip(axes, shown, strict=False):
        event = c["event"]
        first, last = c["first"], c["last"]
        indices = slice(first, last + 1)
        time = np.asarray(rows[event]["time"])[indices]
        for label, data in forecasts[event].items():
            curve = np.asarray(data)[indices]
            axis.plot(
                time,
                curve - curve[0],
                color=colors[labels.index(label)],
                marker="." if len(time) <= 8 else None,
                linewidth=2.2 if label == "Observed" else 1.55,
                linestyle=line_styles[labels.index(label)],
                label=label,
            )
        axis.scatter(
            [time[-1]],
            [c["sign"] * c["minimum_change"]],
            marker="x",
            color="#555",
            label="Required change boundary",
        )
        axis.set(
            title=f"{event}  ·  t = {number(time[0])} to {number(time[-1])}",
            xlabel="Time",
            ylabel=f"Change ({unit})" if unit else "Change",
        )
        axis.grid(axis="y", alpha=0.23)
    for axis in axes[len(shown) :]:
        axis.remove()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="outside upper center",
        ncols=min(3, len(names)),
        frameon=False,
    )
    fig.savefig(path)


def render(root: Path, public: Path, summary: dict) -> None:
    """Render training curves and the exact evidence used to select an endpoint."""
    path = root / "REPORT.html"
    html = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Turn-constrained memory fits</title><style>{STYLE}</style></head>"
        "<body><h1>Can one memory reproduce the observed turns?</h1>"
        f"<p>Public task <code>{escape(summary['task'])}</code></p>"
    ]
    if summary["status"] != "complete":
        html.append(f"<p>{escape(summary['reason'].replace('_', ' '))}.</p>")
        path.write_text("".join(html) + "</body></html>", encoding="utf-8")
        return
    plan = sealed_read(root / "plan.json")
    evidence = sealed_read(root / "evidence.json")
    if plan["artifact_sha256"] != summary["plan"] or (
        evidence["artifact_sha256"] != summary["evidence"]
        or evidence["plan"] != summary["plan"]
    ):
        raise ValueError("Report evidence differs from the scored experiment")
    bounds = evidence["bounds"]
    proof = evidence["capacity"]
    starts, actions = summary["starts"], summary["actions"]
    target, unit = summary["target"], summary["unit"]
    rows = prior.fixed.pilot.load_rows(public, "train")
    decisions = summary["decisions"]
    chosen = decisions["constrained"]["selected"]
    methods = ("archived", "unconstrained", "constrained")
    reasons = {
        "retained_parent": "Prior scalar retained as fallback",
        "no_qualified_parent": "No eligible starting model",
        "strict_adequacy": "Strict training criteria passed",
        "protected_improvement": "Protected improvement",
    }
    html.extend(
        [
            "<h2>Training decision</h2>",
            _table(
                ["Search", "Decision", "Selected forecast"],
                [
                    [
                        m.capitalize(),
                        reasons[decisions[m]["reason"]],
                        _label(actions[decisions[m]["selected"]], starts)
                        if decisions[m]["selected"]
                        else "—",
                    ]
                    for m in methods
                ],
            ),
            "<p>The expanded searches included all archived forecasts. Each new fit "
            "used the same rate grid as its control. Each search used eight "
            "fitting events and four separate training events for selection. "
            "The equations and choice were sealed before scoring four more training "
            "events for confirmation.</p>",
        ]
    )
    if bounds:
        epsilon = evidence["trigger"]["min_uniform_error"]
        html.extend(
            [
                "<h2>Required changes during constant-input intervals</h2>"
                f"<p>The endpoint tolerance ε is {number(epsilon)} {escape(unit)}. "
                "When both endpoint levels agree within ε, a rising or "
                "falling forecast must change in the observed direction by at least "
                "|observed change| - 2ε. The inequalities constrain changes. The level "
                "error column below checks actual agreement at the endpoints.</p>",
                _table(
                    [
                        "Fitting event",
                        "Times",
                        "Observed levels",
                        "Observed change",
                        "Required signed change",
                    ],
                    [
                        [
                            b["event"],
                            " → ".join(
                                number(rows[b["event"]]["time"][i])
                                for i in (b["first"], b["last"])
                            ),
                            " → ".join(map(number, b["observed_values"])),
                            number(b["observed_change"]),
                            ("≥ " if b["sign"] == 1 else "≤ ")
                            + number(b["sign"] * b["minimum_change"]),
                        ]
                        for b in bounds
                    ],
                ),
            ]
        )
    excluded = [n for n, r in proof["drivers"].items() if r["strict_turns_impossible"]]
    if proof["drivers"]:
        units = escape(unit) or "target units"
        html.append(
            "<h2>What can the equation family reproduce?</h2><p>On a hold of every "
            "continuous piecewise-linear input, a scalar affine equation with one "
            "real decaying memory can have at most one turn. The sampled distance to "
            "a curve with at most one turn gives a parameter-independent lower bound "
            f"of {number(proof['max_error_lower_bound'])} {units} on the largest "
            "absolute error over the assessed holds.</p>"
        )
        if excluded:
            html.append(
                "<p>The memory derivative keeps its sign while its driving input "
                "stays constant. A peak requires a negative memory derivative and "
                "a valley a positive one during separate constant-input holds. "
                "These requirements give the following coefficient-independent "
                "exclusions.</p>"
                + _table(
                    [
                        "Excluded driver",
                        "Event",
                        "Driver constant over times",
                        "Maximum-error lower bound",
                    ],
                    [
                        [
                            n,
                            proof["drivers"][n]["proof"]["event"],
                            " to ".join(
                                map(
                                    number,
                                    proof["drivers"][n]["proof"]["constant_times"],
                                )
                            ),
                            number(proof["drivers"][n]["uniform_error_lower_bound"]),
                        ]
                        for n in sorted(excluded)
                    ],
                )
            )
        html.append(
            "<p>For every other driver, absence of a verified fit on the sampled "
            "rate grid leaves other real rate values unresolved. Reproducing the "
            "signed changes still allows errors elsewhere on the trajectory.</p>"
        )
    html.append("<h2>Forecasts from the matched fits</h2>")
    if not summary["fits"]:
        html.append(
            f"<p>No memory fit was nominated. Upstream outcome "
            f"“{escape(summary['nomination_reason'].replace('_', ' '))}”.</p>"
        )
    else:
        counts = []
        for k, saved in sorted(summary["fits"].items()):
            record = sealed_read(root / saved["receipt"])
            if record["artifact_sha256"] != saved["digest"]:
                raise ValueError("Report uses a different saved fit")
            res = record["result"]
            counts.append(
                [
                    _label(actions[k], starts),
                    res["rate_pairs"],
                    *[
                        ", ".join(
                            f"{s.replace('_', ' ')} ({n})"
                            for s, n in sorted(res["status_counts"][m].items())
                        )
                        for m in methods[1:]
                    ],
                ]
            )
        html.extend(
            [
                "<details><summary>Numerical status by parent and driver</summary>",
                _table(
                    [
                        "Starting equation and driver",
                        "Rate pairs per arm",
                        "Unconstrained",
                        "Constrained",
                    ],
                    sorted(counts),
                ),
                "</details>",
            ]
        )
    html.extend(
        [
            "<p>Each panel gives mean event NMSE / number of failed shape "
            "checks. A constrained fit must also pass independent replay of every "
            "signed inequality. Each grid contributes its lowest fitting-error "
            "verified endpoint. The table includes controls and unsuccessful fits.</p>"
        ]
    )
    score_rows = []
    for key, r in sorted(
        actions.items(),
        key=lambda kv: (_label(kv[1], starts), methods.index(kv[1]["method"]), kv[0]),
    ):
        audit = r["margin_audit"]
        valid = bool(audit and audit["applicable"])
        score_rows.append(
            [
                _label(r, starts),
                r["method"],
                *[
                    _assessment(r, p) if "model" in r else "—"
                    for p in ("fitting", "selection", "confirmation")
                ],
                (
                    f"{sum(x['passed'] for x in audit['rows'])}/{len(bounds)}"
                    if valid
                    else "—"
                ),
                number(
                    max(x["endpoint_error"] for x in audit["rows"]) if valid else None
                ),
                "Selected"
                if key == chosen
                else ("" if r.get("model") else "No verified fit"),
            ]
        )
    html.append(
        _table(
            [
                "Starting equation and driver",
                "Fit",
                "F",
                "S",
                "C",
                "Margins passed",
                "Largest endpoint level error",
                "Constrained search",
            ],
            score_rows,
        )
    )

    example = summary["diagnostic"]
    if example:
        diag = actions[example]
        failed = []
        for k, e in diag["selection"]["events"].items():
            features = [
                name for name, passed in e["features"].items() if passed is False
            ]
            if not features:
                continue
            r = rows[k]
            pred = _forecast(diag["model"], r, target)
            w = prior.fixed.shapes.measure_shape(
                r["time"], r["targets"][target], pred, summary["scale"]
            )["witnesses"]

            levels = [
                ", ".join(
                    f"{p['kind']} {number(p['level'])} at {number(p['time'])}"
                    for p in w[f"{which}_turns"]
                )
                or "none"
                for which in ("observed", "predicted")
            ]
            failed.append(
                [
                    k,
                    ", ".join(x.replace("_", " ") for x in sorted(features)),
                    f"{number(w['observed_range'])} / {number(w['predicted_range'])}",
                    f"{number(w['observed_late_change'])} / "
                    f"{number(w['predicted_late_change'])}",
                    " / ".join(levels),
                    number(w["level_tolerance"]),
                ]
            )
        if failed:
            html.extend(
                [
                    "<h2>Where the constrained diagnostic missed selection shapes</h2>",
                    f"<p>{escape(_label(diag, starts))}. Each entry below compares "
                    "observed / forecast on the same event. The excursion is the "
                    "maximum minus the minimum. Late change is the difference between "
                    "the final value and the value 80% through the event.</p>",
                    _table(
                        [
                            "Selection event",
                            "Failed checks",
                            "Excursion",
                            "Late change",
                            "Turning levels and times",
                            "Level tolerance",
                        ],
                        failed,
                    ),
                ]
            )
    # Plot a control when no eligible constrained diagnostic exists. Pick using
    # the sorted fit roster, independent of all confirmation scores.
    source = (
        actions[example]["source"]
        if example
        else next(iter(sorted(summary["fits"])), None)
    )
    models = {}
    for label, key in (
        ("Selected", chosen),
        ("Archived memory", source),
        ("Unconstrained", f"{source}|unconstrained"),
        ("Constrained", f"{source}|constrained"),
    ):
        if key in actions and actions[key].get("model") and key not in models.values():
            models[label] = key
    if models:
        events = (
            sorted({b["event"] for b in bounds}) + summary["events"]["confirmation"]
        )
        forecasts, panels = {}, []
        for e in events:
            row = rows[e]
            pred = {
                label: _forecast(actions[k]["model"], row, target)
                for label, k in models.items()
            }
            forecasts[e] = {"Observed": row["targets"][target], **pred}
            panels.append(
                {
                    "id": e,
                    "time": row["time"],
                    "observed": row["targets"][target],
                    "predictions": pred,
                }
            )
        html.append("<h2>Training trajectories</h2>")
        if source:
            html.append(
                f"<p>The matched curves use {escape(_label(actions[source], starts))}. "
                + (
                    "This constrained fit had the lowest sum of fitting and selection "
                    "NMSE among constrained fits from eligible starting models."
                    if example
                    else "The first nominated driver is shown for diagnosis."
                )
                + "</p>"
            )
        plot_forecasts(root / "training-forecasts.png", panels, target, unit)
        html.append(
            "<figure><img src='training-forecasts.png' alt='Observed training "
            "events, forecasts and residuals'><figcaption>Full fitting events "
            "with material holds, followed by the four confirmation events. "
            "Residuals are forecast minus observation.</figcaption></figure>"
        )
        if bounds:
            _plot_turns(root / "witness-changes.png", bounds, rows, forecasts, unit)
            html.append(
                "<figure><img src='witness-changes.png' alt='Observed and "
                "predicted changes over the witnessed fitting intervals'>"
                "<figcaption>Each curve starts at its own first value. The cross "
                "marks the required endpoint change. At most eight pairs are "
                "plotted in event and time order.</figcaption></figure>"
            )
            html.append(
                _table(
                    ["Fitting event", "Indices", "Observed change", *models],
                    [
                        [
                            b["event"],
                            f"{b['first']} → {b['last']}",
                            number(b["observed_change"]),
                            *(
                                number(
                                    forecasts[b["event"]][label][b["last"]]
                                    - forecasts[b["event"]][label][b["first"]]
                                )
                                for label in models
                            ),
                        ]
                        for b in bounds
                    ],
                )
            )
        html.append("<details><summary>Equations in the figures</summary>")
        for label, k in models.items():
            html.append(
                f"<h3>{escape(label)}</h3><pre>{escape(_equation(actions[k]['model']))}</pre>"
            )
        html.append("</details>")
    for req in summary["public_mechanisms"]["requirements"]:
        html.append(f"<p>Public mechanism under review. {escape(req['text'])}</p>")
    html.append(
        "<p>Physical role assignments remain unresolved. This comparison used "
        "only public training events.</p></body></html>"
    )
    path.write_text("".join(html), encoding="utf-8")
