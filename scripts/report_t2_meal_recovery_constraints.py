"""Compare the three successive meal-response revisions on identical training events."""

from __future__ import annotations

import argparse
import base64
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.signal import find_peaks

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import report_t2_meal_history_revision as base
from scripts import report_t2_meal_shape_revision as shapes

DEFAULT = base.DEFAULT.parent / "t2-meal-recovery-constraints-20261201"
PULSE = shapes.DEFAULT
NAMES = {
    "parent": "Reference",
    "pulse": "Pulse with late recovery",
    "pulse_selected": "Earlier pulse selection",
    "fixed96": "96 centers, unconstrained",
    "constrained96": "96 centers, calibrated",
    "capacity_selected": "Earlier capacity selection",
    "selected": "Current selection",
}
IDS = ("train_005", "train_008", "train_009", "train_010")


def worst_knot(curves: dict, arm: str) -> dict:
    """Find the largest post-initialization insulin error across whole events."""
    candidates = []
    for key, c in curves.items():
        obs = np.asarray(c["observed"]["I"])
        pred = np.asarray(c["predictions"][arm]["I"])
        residual = pred - obs
        index = 1 + int(np.argmax(abs(residual[1:])))
        candidates.append(
            {
                "event": key,
                "index": index,
                "time": c["time"][index],
                "measured": float(obs[index]),
                "predicted": float(pred[index]),
                "error": float(residual[index]),
                "absolute_error": float(abs(residual[index])),
            }
        )
    return max(candidates, key=lambda x: x["absolute_error"])


def draw_witness(curve: dict, witness: dict, arms: dict, filename: Path) -> str:
    """Zoom to the late declining limb and mark the separation at the witness time."""
    t = np.asarray(curve["time"])
    mid = witness["time"]
    fig = Figure(figsize=(8, 3.65), layout="constrained")
    ax = fig.subplots()
    ax.plot(t, curve["observed"]["I"], color="#1c2935", lw=2.2, label="Measured")
    for name, (label, color, style) in arms.items():
        ax.plot(
            t, curve["predictions"][name]["I"], style, color=color, lw=1.6, label=label
        )
    ax.vlines(
        mid,
        min(witness["predicted"], witness["measured"]),
        max(witness["predicted"], witness["measured"]),
        lw=1.6,
        color="#b93143",
    )
    ax.scatter(
        [mid, mid],
        [witness["predicted"], witness["measured"]],
        s=25,
        color="#b93143",
        zorder=4,
    )
    ax.set_xlim(max(t[0], mid - 40), min(t[-1], mid + 45))
    visible = (t >= mid - 40) & (t <= mid + 45)
    traces = [np.asarray(curve["observed"]["I"])[visible]] + [
        np.asarray(curve["predictions"][name]["I"])[visible] for name in arms
    ]
    ax.set_ylim(min(x.min() for x in traces) - 6, max(x.max() for x in traces) + 8)
    ax.set(xlabel="Time (min)", ylabel="Insulin (pmol/L)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncols=2, fontsize=8)
    fig.savefig(filename, dpi=150)
    return base64.b64encode(filename.read_bytes()).decode("ascii")


def combine(row: dict, pulse: dict) -> dict:
    """Join forecasts only when the observations, fit and reference agree exactly."""
    for key in ("event", "time", "role", "fold", "observed", "inputs", "variances"):
        if row[key] != pulse[key]:
            raise ValueError(f"Different {key} in linked forecasts")
    curves = row["predictions"]
    if curves["parent"] != pulse["predictions"]["parent"]:
        raise ValueError("Different reference model in linked forecasts")
    return row | {
        "predictions": curves
        | {
            "pulse": pulse["predictions"]["protected_pulse_recovery"],
            "pulse_selected": pulse["predictions"]["selected"],
        }
    }


def size_report(root: Path, pulse_root: Path, summary: dict, pulse_s: dict) -> dict:
    """Count fitted shared correction weights, distinguishing data-chosen centers."""
    pulse = sealed_read(pulse_root / "fits/full/protected_pulse_recovery.json")
    if (
        pulse_s["folds"]["full"]["endpoints"]["protected_pulse_recovery"]
        != pulse["artifact_sha256"]
    ):
        raise ValueError("Wrong pulse endpoint")
    calibrated = sealed_read(root / "fits/full/constrained96.json")
    if summary["folds"]["full"]["identity"]["fit"] != calibrated["artifact_sha256"]:
        raise ValueError("Wrong calibrated endpoint")
    ep = calibrated["value"]
    if len(ep["centers"]) != len(ep["alpha"]) or len(ep["alpha"]) != len(ep["beta"]):
        raise ValueError("Unmatched center and coefficient dimensions")
    calibration = ep["constraint_audit"]
    chosen_round = calibration["selected_round"]
    count = (
        sum(calibration["rounds"][chosen_round - 1]["constraints_by_kind"].values())
        if chosen_round is not None
        else 0
    )
    return {
        "pulse": len(pulse["value"]["coefficients"]),
        "centers": len(ep["centers"]),
        "dimensions": len(ep["centers"][0]),
        "weights": len(ep["alpha"]) + len(ep["beta"]),
        "full_selected": summary["folds"]["full"]["selected"],
        "inequalities": count,
    }


def draw(curves: dict, filename: Path) -> None:
    """Show the largest meal and every split-meal event for each evaluation role."""
    fig = Figure(figsize=(15, 6.2), layout="constrained")
    axes = fig.subplots(2, 4)
    colors = {
        "observed": "#182830",
        "pulse": "#bb7658",
        "fixed96": "#986ba3",
        "constrained96": "#007471",
        "selected": "#1e5fbf",
    }
    styles = {"pulse": "--", "fixed96": ":", "constrained96": "-.", "selected": "-"}
    for row, role in zip(axes, base.ROLES, strict=True):
        kind = "Omitted schedules" if role == "assessment" else "All training"
        for ax, key in zip(row, IDS, strict=True):
            c = curves[role][key]
            t = c["time"]
            ax.plot(
                t,
                c["observed"]["I"],
                color=colors["observed"],
                lw=2.2,
                label="Observed",
            )
            for arm, ls in styles.items():
                # Overlay coincident predictions with distinctive dashes.
                ax.plot(
                    t,
                    c["predictions"][arm]["I"],
                    ls,
                    color=colors[arm],
                    lw=1.5 if arm != "selected" else 1,
                    label=NAMES[arm],
                )
            for a, b in base.meal_intervals(t, c["inputs"][base.MEAL]):
                ax.axvspan(a, b, color="#efc26c", alpha=0.27)
            ax.set_title(
                f"{key} · {kind}",
                size=10,
            )
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Time (min)")
    fig.supylabel("Insulin (pmol/L)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncols=5,
        frameon=False,
        loc="outside upper center",
        fontsize=9,
    )
    fig.savefig(filename, dpi=155)


def metric_table(audits: dict, role: str, key: str) -> str:
    rows = []
    for name, data in audits[role].items():
        s = data[key]
        rows.append(
            [
                NAMES[name],
                f"{s['nmse']:.5f}",
                *(f"{s['target_nmse'][k]:.5f}" for k in base.shape.TARGETS),
                f"{s['peak_time_mae_min']:.1f}",
                f"{s['rise_mae']:.2f}",
                f"{s['late_change_mae']:.2f}",
                f"{s['end_level_mae']:.2f}",
                *(
                    f"{s['checks'][k]['matched']}/{s['checks'][k]['applicable']}"
                    for k in base.shape.CHECKS
                ),
                f"{len(s['all_meal_checks_matched'])}/{s['meal_events']}",
            ]
        )
    return base._table(
        [
            "Model or selection policy",
            "Mean NMSE",
            "Gp NMSE",
            "I NMSE",
            "U NMSE",
            "Peak MAE (min)",
            "Rise MAE",
            "Late change MAE",
            "Final level MAE",
            *base.shape.CHECKS.values(),
            "All checks",
        ],
        rows,
    )


def peaks_table(audits: dict) -> str:
    def times(x):
        return ", ".join(f"{u:g}" for u in x) or "None"

    rows = []
    for role, arms in audits.items():
        for i in arms["selected"]["split"]:
            peaks = arms["selected"]["split"][i]["observed"]
            rows.append(
                [
                    base.ROLE_NAMES[role],
                    i,
                    times(peaks),
                    *[
                        times(arms[a]["split"][i]["forecast"])
                        for a in (
                            "parent",
                            "pulse",
                            "fixed96",
                            "constrained96",
                            "selected",
                        )
                    ],
                ]
            )
    return base._table(
        [
            "Event use",
            "Split meal",
            "Observed",
            *(
                NAMES[n]
                for n in ("parent", "pulse", "fixed96", "constrained96", "selected")
            ),
        ],
        rows,
    )


def target_errors(time, observed, forecast, onset):
    """Compute dominant-peak and recovery errors in one target's own units."""
    t, obs, pred = [np.asarray(x, dtype=float) for x in (time, observed, forecast)]
    start = int(np.searchsorted(t, onset))
    maxima = [start + int(np.argmax(v[start:])) for v in (obs, pred)]
    i, j = maxima
    residual = pred - obs
    return {
        "timing_min": float(t[j] - t[i]),
        "rise": float((pred[j] - pred[start]) - (obs[i] - obs[start])),
        "end": float(residual[-1]),
        "late_change": float(residual[-1] - np.interp(t[-1] - 60, t, residual))
        if t[-1] - t[start] >= 60
        else None,
    }


def other_targets(curves: dict, audits: dict) -> dict:
    result = {}
    for role, events in curves.items():
        result[role] = {}
        for arm in ("parent", "constrained96", "selected"):
            by_target = {}
            for target in ("Gp", "U"):
                scores = {}
                for k, e in audits[role][arm]["events"].items():
                    if not e["meal_count"]:
                        continue
                    row = events[k]
                    scores[k] = target_errors(
                        row["time"],
                        row["observed"][target],
                        row["predictions"][arm][target],
                        e["onset_min"],
                    )
                means = {}
                for field in ("timing_min", "rise", "end", "late_change"):
                    vals = [
                        abs(v[field]) for v in scores.values() if v[field] is not None
                    ]
                    means[field] = float(np.mean(vals)) if vals else None
                by_target[target] = {"events": scores, "mae": means}
            result[role][arm] = by_target
    return result


def other_table(data: dict) -> str:
    return base._table(
        [
            "Event use",
            "Model",
            "Target",
            "Peak timing MAE (min)",
            "Rise MAE",
            "Final level MAE",
            "Final-hour change MAE",
        ],
        [
            [
                base.ROLE_NAMES[role],
                NAMES[arm],
                "Gp (mg/kg)" if n == "Gp" else "U (mg/kg/min)",
                *[
                    base._number(score["mae"][k], 3)
                    for k in ("timing_min", "rise", "end", "late_change")
                ],
            ]
            for role, arms in data.items()
            for arm, targets in arms.items()
            for n, score in targets.items()
        ],
    )


def report(root: Path, pulse_root: Path) -> Path:
    s, p = sealed_read(root / "summary.json"), sealed_read(pulse_root / "summary.json")
    size = size_report(root, pulse_root, s, p)
    curves, audits = {}, {}
    for role in base.ROLES:
        new = base.load_curves(root, s, role)
        previous = base.load_curves(pulse_root, p, role)
        curves[role] = {k: combine(row, previous[k]) for k, row in new.items()}
        audits[role] = shapes.summarize(curves[role], tuple(NAMES))
        for k, v in audits[role].items():
            linked = (
                p[role]["protected_pulse_recovery"]
                if k == "pulse"
                else p[role]["selected"]
                if k == "pulse_selected"
                else s[role][k]
            )
            if not np.isclose(
                v["summary"]["nmse"], linked["metrics"]["nmse"], rtol=1e-10, atol=1e-12
            ):
                raise ValueError("Different forecast metric in combined audit")
    other = other_targets(curves, audits)
    sealed_write(
        root / "comparison-audit.json",
        {
            "experiment": s["artifact_sha256"],
            "previous_experiment": p["artifact_sha256"],
            "parameters": size,
            "roles": audits,
            "glucose_disposal_shapes": other,
        },
    )
    fig = root / "large-and-split-meals.png"
    draw(curves, fig)
    img = base64.b64encode(fig.read_bytes()).decode("ascii")
    witness = worst_knot(curves["full"], "constrained96")
    event = curves["full"][witness["event"]]
    dose = np.trapezoid(event["inputs"][base.MEAL], event["time"])
    before = event["predictions"]["fixed96"]["I"][witness["index"]]
    peak_note = ""
    y = event["predictions"]["constrained96"]["I"]
    indices, features = find_peaks(y, prominence=(0, None))
    for i, prom in zip(indices, features["prominences"], strict=True):
        time = event["time"][i]
        if abs(time - witness["time"]) <= 10 and 0 < prom < base.shape.PROMINENCE:
            peak_note = (
                f"The calibrated curve had a local maximum at minute {time:g} with "
                f"prominence {prom:.2f} pmol/L, below the 10 pmol/L counting threshold."
            )
            break
    detail = draw_witness(
        event,
        witness,
        {
            "fixed96": ("96 centers, unconstrained", "#895b93", ":"),
            "constrained96": (
                "96 centers, calibrated",
                "#007471",
                "-.",
            ),
        },
        root / "recovery-witness.png",
    )
    folds = base._table(
        [
            "Fold",
            "Fit schedules",
            "Selection schedules",
            "Assessment schedules",
            "Chosen model",
        ],
        [
            [
                k,
                ", ".join(v["fit_ids"]),
                ", ".join(v["selection_ids"]),
                ", ".join(v["assessment_ids"]),
                v["selected"],
            ]
            for k, v in s["folds"].items()
            if k != "full"
        ],
    )
    full = audits["full"]["selected"]["summary"]
    held = audits["assessment"]["selected"]["meal_only"]
    whole = audits["assessment"]["selected"]["summary"]
    fixed = audits["assessment"]["constrained96"]["meal_only"]
    dossier = {role: base.audit_role(c) for role, c in curves.items()}
    followup = root.parent / "t2-meal-curve-guard-20261201" / "REPORT.html"
    followup_link = (
        '<p><a href="../t2-meal-curve-guard-20261201/REPORT.html">Follow-up on '
        "the complete insulin curve</a></p>"
        if followup.is_file()
        else ""
    )

    def n(s):
        return f"{len(s['all_meal_checks_matched'])}/{s['meal_events']}"

    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>T2 meal-response revisions</title><style>
body{{font:16px/1.55 system-ui;color:#17353b;max-width:90rem;margin:2rem auto;
padding:0 3%}}h1,h2{{line-height:1.2}}p{{max-width:91ch}}img{{width:100%}}
table{{border-collapse:collapse;width:100%;font-size:.89rem}}
td,th{{padding:.46em;text-align:left;border-bottom:1px solid #cedbdc}}
th{{background:#e9f1ef}}.scroll{{overflow:auto}}details{{margin:1rem 0}}
summary{{cursor:pointer;font-weight:600}}</style><main>
<h1>How closely can a shared meal-response model reproduce the T2 training events?</h1>
<p>The exported model is <b>{escape(size["full_selected"])}</b>. In full-data replay
it met every applicable insulin shape criterion on <b>{n(full)} meal schedules</b>.
Across the same sixteen events, including five untreated controls, its three-target
NMSE was {full["nmse"]:.5f}.</p>
<p>When entire schedules were omitted from fitting and selection, the implemented policy
met every applicable insulin criterion on <b>{n(held)} meal-only events</b>. The
calibrated 96-center family gave {n(fixed)} on these events. Adding
the sole infusion-plus-meal event gives {n(whole)} for the selected policy. These
internal training rotations reuse schedules examined during family development. The
official benchmark validation and test trajectories were kept separate.</p>
<h2>A missed portion of the recovery curve</h2>
<p>On the {dose:g} g meal in {escape(witness["event"])}, the calibrated model predicted
{witness["predicted"]:.2f} pmol/L at minute {witness["time"]:g}, when the observed level
was {witness["measured"]:.2f} pmol/L. The discrepancy of
<b>{witness["absolute_error"]:.2f} pmol/L</b> was its largest training error across
all sixteen insulin curves. At the same minute, the unconstrained model predicted
{before:.2f} pmol/L. The peak, endpoint and final-hour checks leave the intervening
decline only partially constrained. {peak_note}</p>
<img style="max-width:800px" src="data:image/png;base64,{detail}"
alt="Recovery after the largest meal, with the observed and calibrated values marked">
{followup_link}
<h2>All sixteen events in the final fit</h2>{metric_table(audits, "full", "summary")}
<p>NMSE averages all sixteen events equally and divides each target's mean squared
error after time zero by its fitting-event variance. Meal-specific timing and errors
average the eleven meal events. Insulin levels and changes are expressed in pmol/L.</p>
<h2>Ten omitted meal-only events</h2>{metric_table(audits, "assessment", "meal_only")}
<p>Each event is omitted once, in a group of four. The single meal-plus-infusion event
is separate because its fold saw no positive infusion during fitting. No fitting or
selection decision is recomputed when the table excludes that event.</p>
<h2>All sixteen omitted schedules, including infusion and untreated controls</h2>
{metric_table(audits, "assessment", "summary")}
<h2>Glucose and disposal after meals</h2>{other_table(other)}
<p>These signed-error magnitudes use all eleven meal events and the physical units of
each target. Peak time is the first occurrence of the maximum from first meal onset
to event end. Peak rise is the difference from the target level at onset. These
descriptions include algebraic disposal. Only insulin has study match tolerances.</p>
<h2>Peak times for every split meal</h2>{peaks_table(audits)}
<p>Each entry gives the minutes of the interior insulin peaks after the first meal with
prominence of at least 10 pmol/L. The split check requires equal counts with each peak
within 10 minutes. Rise tolerance is the larger of 5 pmol/L and 10% of measured rise.
Final-hour changes and final insulin levels each have a 5 pmol/L tolerance. These are
study diagnostics.</p>
<img src="data:image/png;base64,{img}" alt="Largest and three split meals">
<p>Shading marks meals. First row uses omitted schedules. Second row uses all-training
fits. Each panel compares observations with shared equations on the same time axis.</p>
<h2>Model size and selection</h2>
<p>Model counts refer to the fitted correction weights added to the common reference.
The pulse recovery model adds {size["pulse"]} weights. Each flexible model uses
{size["centers"]} Gaussian centers on {size["dimensions"]} causal inputs and adds
{size["weights"]} shared weights, half for insulin and half for disposal. Calibration
changes these weights. Both flexible models also use centers, input scales, and a kernel
width determined from fit events. The weights are shared across events.</p>
<p>The flexible insulin model multiplies the reference insulin by exp(L), with a bound
on L. This log correction follows an eight-minute lag driven by a weighted sum of the
meal-gated Gaussian functions. The chosen calibration round enforced
{size["inequalities"]} conditions on log responses and physical concentrations. These
cover peak rise, extrema ordering, drop and rebound, final level and final-hour change.
The calibration then re-estimates disposal weights
from the same fitting events. This flexible fit establishes which measured shapes the
family can express. The individual terms still need physiological interpretation.</p>
<p>On each fold the two candidate revisions and the reference compete. An eligible model
must preserve every target's NMSE on both fitting and selection events. The choice then
maximizes the number of complete meal matches, followed by the number of individual
matches, followed by the combined trajectory and shape score.</p>
{folds}
<h2>Untreated and insulin-infusion controls</h2>{base._control_table(dossier)}
<details><summary>Final model errors on every training event</summary>
{base._event_table(dossier["full"], curves["full"])}</details>
<details><summary>Selected model errors on each omitted event</summary>
{base._event_table(dossier["assessment"], curves["assessment"])}</details>
<p><a href="comparison-audit.json">Machine-readable per-event results</a></p></main>
</html>"""
    path = root / "REPORT.html"
    path.write_text(html)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEFAULT)
    cli.add_argument("--pulse-root", type=Path, default=PULSE)
    args = cli.parse_args()
    print(report(args.root, args.pulse_root))
