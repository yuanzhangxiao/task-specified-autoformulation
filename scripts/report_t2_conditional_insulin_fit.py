"""Illustrate the insulin-only refits with measured and forecast glucose."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import t2_conditional_insulin_fit as engine
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.report_t2_paired_peak_delays import number
from scripts.t2_meal_revision_fits import MEAL

DEFAULT = Path("output/t2-conditional-insulin-fit-v1")
MODELS = ("archived", "simulated", "measured")
SIGNALS = ("measured", "simulated")
EXAMPLES = {"train_009": "45 g + 45 g", "train_010": "30 g + 60 g"}
MODEL_NAMES = {
    "archived": "Original coefficients",
    "simulated": "Fit with simulated glucose",
    "measured": "Fit with measured glucose",
}
COLORS = {"archived": "#775b49", "measured": "#18787c", "simulated": "#785194"}
LINESTYLES = {"archived": ":", "simulated": "--", "measured": "-."}


def peaks_text(times: list | None) -> str:
    """Distinguish a missing meal window from a response with no prominent peak."""
    if times is None:
        return "No meal"
    if not times:
        return "None"
    return ", ".join(f"{t:g}" for t in times)


def schedule_rows(result: dict, role: str) -> list:
    """Keep the fold distinct whenever a schedule appears in more than one fit."""
    rows = []
    for event, label in EXAMPLES.items():
        for fold, cohort in sorted(result["events"][role].items()):
            if event not in cohort:
                continue
            rec = cohort[event]
            for signal in SIGNALS:
                rows.append(
                    [
                        label,
                        fold,
                        signal.capitalize(),
                        peaks_text(rec["observed"]["peaks"]),
                        *(
                            peaks_text(rec["scores"][model][signal]["peaks"])
                            for model in MODELS
                        ),
                    ]
                )
    return rows


def schedule_table(result: dict, role: str) -> str:
    return _table(
        [
            "Meal",
            "Fold",
            "Glucose in replay",
            "Observed peaks (min)",
            *(MODEL_NAMES[k] for k in MODELS),
        ],
        schedule_rows(result, role),
    )


def aggregate(result: dict, role: str, model: str, signal: str) -> dict:
    """Average equally over meal-only event/fit pairs; preserve split denominators."""
    scores = []
    split = []
    for group in result["events"][role].values():
        for event, rec in group.items():
            if result["groups"][event] != "meal_only":
                continue
            score = rec["scores"][model][signal]
            scores.append(score)
            if event in EXAMPLES:
                split.append(score)
    if not scores or not split:
        raise ValueError(
            "The phase needs meal-only schedules and both-peak evaluations"
        )
    return {
        "insulin_nmse": float(np.mean([s["insulin_nmse"] for s in scores])),
        "full_nmse": (
            float(np.mean([s["full_nmse"] for s in scores]))
            if signal == "simulated"
            else None
        ),
        "peaks_pass": sum(bool(s["peak_pass"]) for s in split),
        "peak_examples": len(split),
        "events": len(scores),
    }


def comparison(result: dict) -> str:
    rows = []
    for model in MODELS:
        for signal in SIGNALS:
            metrics = [
                aggregate(result, role, model, signal)
                for role in ("fit", "selection", "omitted")
            ]
            rows.append(
                [
                    MODEL_NAMES[model],
                    signal.capitalize(),
                    *(f"{m['peaks_pass']}/{m['peak_examples']}" for m in metrics),
                    *(number(m["insulin_nmse"], 4) for m in metrics),
                    number(metrics[-1]["full_nmse"], 4),
                ]
            )
    return _table(
        [
            "Coefficients",
            "Glucose in replay",
            "Peaks fitted",
            "Peaks selection",
            "Peaks omitted",
            "Insulin NMSE fitted",
            "Insulin NMSE selection",
            "Insulin NMSE omitted",
            "Three-target NMSE omitted",
        ],
        rows,
    )


def plot(curves: dict, output: Path) -> None:
    """Plot both refits twice, changing only the glucose signal between rows."""
    fig = Figure(figsize=(10.8, 6.3), layout="constrained")
    axes = fig.subplots(2, 2, sharex="col", sharey="col")
    for col, (event, title) in enumerate(EXAMPLES.items()):
        data = curves[event]
        for row, signal in enumerate(SIGNALS):
            ax = axes[row, col]
            t = data["time"]
            if "inputs" in data:
                for start, end in meal_intervals(t, data["inputs"][MEAL]):
                    ax.axvspan(start, end, color="#e3ebdc", lw=0)
            ax.plot(t, data["observed"]["I"], color="#192a39", lw=2.1)
            for model in MODELS:
                ax.plot(
                    t,
                    data["insulin"][model][signal],
                    color=COLORS[model],
                    ls=LINESTYLES[model],
                    lw=1.8,
                )
            ax.grid(axis="y", alpha=0.2)
            if not row:
                ax.set_title(title, loc="left")
            else:
                ax.set_xlabel("Time (min)")
            if not col:
                ax.set_ylabel(f"{signal.capitalize()} glucose\nInsulin (pmol/L)")
    handles = [Line2D([], [], color="#192a39", lw=2, label="Observed insulin")]
    handles += [
        Line2D(
            [],
            [],
            color=COLORS[model],
            ls=LINESTYLES[model],
            lw=1.8,
            label=MODEL_NAMES[model],
        )
        for model in MODELS
    ]
    fig.legend(handles=handles, ncols=2, loc="outside upper center", frameon=False)
    fig.savefig(output, dpi=150)


def read_curves(root: Path, result: dict) -> dict:
    """Authenticate the plotted mean forecasts against the omitted event metrics."""
    out = {}
    for event in EXAMPLES:
        rec = sealed_read(root / "curves" / f"{event}.json")
        if rec["event"] != event or rec["choices"] != result["choices"]:
            raise ValueError("Mismatch between plot receipt and locked choices")
        actual = np.asarray(rec["observed"]["I"])
        if actual.shape != (len(rec["time"]),):
            raise ValueError("Insulin and time grid differ")
        scores = result["events"]["omitted"][rec["fold"]][event]["scores"]
        for model in MODELS:
            for signal in SIGNALS:
                y = np.asarray(rec["insulin"][model][signal])
                if y.shape != actual.shape or not np.isfinite(y).all():
                    raise ValueError("Invalid insulin forecast")
                np.testing.assert_allclose(
                    np.sqrt(np.mean((y[1:] - actual[1:]) ** 2)),
                    scores[model][signal]["rmse"],
                    rtol=1e-8,
                    atol=1e-8,
                )
        out[event] = rec
    return out


def capacity_plot(root: Path, audit: dict, result: dict) -> None:
    """Reproduce the two-event shared-vector curves from the same training inputs."""
    from scripts import run_t2_conditional_insulin_fit as study

    original = sealed_read(root / "fits/fold0/measured-archived.json")
    source = result["decisions"]["fold0"]["parent"]
    if audit["source"] != source or original["inputs"]["parent"] != source:
        raise ValueError("Peak profile and fold model have different parents")
    all_rows = study.prior.primary.prior.base.load_rows()
    rows = [all_rows[i] for i in audit["events"]]
    if content_sha256(rows) != audit["rows"]:
        raise ValueError("Peak profile input schedules differ")
    fig = Figure(figsize=(10.8, 3.7), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True)
    colors = ("#192a39", "#a66221", "#287482")
    labels = ("Observed insulin", "Fits peak timing", "Fits whole curves")
    styles = ("-", "--", "-.")
    for ax, row in zip(axes, rows, strict=True):
        i, t, obs = row["trajectory_id"], row["time"], row["targets"]["I"]
        for start, end in meal_intervals(t, row["inputs"][MEAL]):
            ax.axvspan(start, end, color="#e3ebdc", lw=0)
        ax.plot(t, obs, color=colors[0], lw=2.1)
        for index, key in enumerate(("best", "best_curve"), 1):
            model = original["value"] | {"parameters": audit[key]["parameters"]}
            y = engine.predict(model, row, "measured")["I"]
            np.testing.assert_allclose(
                np.sqrt(np.mean((y - obs) ** 2)),
                audit[key]["events"][i]["rmse"],
                rtol=1e-9,
                atol=1e-9,
            )
            ax.plot(t, y, color=colors[index], ls=styles[index], lw=1.8)
        ax.set_title(EXAMPLES[i], loc="left")
        ax.set_xlabel("Time (min)")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Insulin (pmol/L)")
    handles = [
        Line2D([], [], color=color, ls=style, label=name)
        for color, style, name in zip(colors, styles, labels, strict=True)
    ]
    fig.legend(handles=handles, ncols=3, loc="outside upper center", frameon=False)
    fig.savefig(root / "split-capacity.png", dpi=145)


def capacity_section(root: Path, result: dict) -> str:
    """Report existence of a shared timing solution separately from forecasting."""
    audit = sealed_read(root / "capacity.json")
    if (
        audit["source"] != result["decisions"]["fold0"]["parent"]
        or audit["used_for_selection"]
        or audit["other_events_scored"]
        or set(audit["events"]) != set(EXAMPLES)
    ):
        raise ValueError("Expected two fitting schedules and the registered parent")
    counts = audit["counts"]
    refined_text = ""
    timing_fit = "Grid peak timing"
    refined_path = root / "capacity-refined.json"
    if refined_path.exists():
        refined = sealed_read(refined_path)
        if refined["capacity"] != audit["artifact_sha256"]:
            raise ValueError("Refined peak vector belongs to a different profile")
        point = refined["best"]
        timing_fit = "Refined peak fit"
        metrics = {}
        for event, m in point["native"].items():
            trace = point["curves"][event]
            error = np.subtract(trace["predicted"], trace["observed"])
            metrics[event] = m | {"max_abs_error": float(np.max(abs(error)))}
        audit = audit | {"best": {"parameters": point["parameters"], "events": metrics}}
        refined_text = (
            "<p>A subsequent local search around the grid solution found a shared "
            "coefficient vector that matched all four peak times and heights on "
            "these same two fitting schedules. The table and figure use that refined "
            "vector. Fourfold finer integration reproduced the judgments. "
            '<a href="capacity-refined.json">Refined vector and replay</a></p>'
        )
        for event in EXAMPLES:
            if not all(
                point[grid][event]["timing"] and point[grid][event]["both_heights"]
                for grid in ("native", "fine")
            ):
                raise ValueError("Saved refinement does not meet the peak criteria")
        values = []
        for arm in ("free", "positive"):
            fit = refined["arms"][arm]
            for event, m in fit["native"].items():
                values.append(
                    [
                        number(fit["parameters"]["i_glucose"], 3),
                        EXAMPLES[event],
                        peaks_text(m["forecast"]),
                        " / ".join(number(x, 1) for x in m["forecast_heights"]),
                        number(m["lag"], 0),
                        number(m["observed_lag"], 0),
                        number(m["endpoint_error"], 1),
                        number(m["rmse"], 1),
                    ]
                )
        refined_text += _table(
            [
                "Fitted glucose gain",
                "Meal",
                "Peak times",
                "Peak heights (pmol/L)",
                "Insulin lag (min)",
                "Observed lag",
                "Final insulin error (pmol/L)",
                "Insulin RMSE (pmol/L)",
            ],
            values,
        )
        refined_text += (
            "<p>At a glucose gain of 0.15 the correct peak is dominant on both meals "
            "and the lag is within ten minutes on both. Final insulin levels are "
            "still too high on both schedules.</p>"
        )
    capacity_plot(root, audit, result)
    values = []
    for event, label in EXAMPLES.items():
        for key, method in (
            ("best", timing_fit),
            ("best_curve", "Fits whole curves"),
        ):
            m = audit[key]["events"][event]
            values.append(
                [
                    label,
                    method,
                    peaks_text(m["observed"]),
                    peaks_text(m["forecast"]),
                    number(m["rmse"], 1),
                    number(m["max_abs_error"], 1),
                ]
            )
    table = _table(
        [
            "Meal",
            "Vector chosen by",
            "Observed peaks",
            "Produced peaks",
            "Insulin RMSE",
            "Largest insulin error",
        ],
        values,
    )
    return f"""<h2>Can one coefficient vector reproduce both pairs at all?</h2>
<p>Yes. We supplied measured glucose and fitted a single shared vector directly to
both split meals from fold 0's fitting set. For each point on a finite grid of
time constants, background drives and peak constraints, a linear program fitted two
shared gains to minimize the worst scaled insulin error across both trajectories.
The exact equation then replayed each reported vector. Of {counts["attempts"]:,}
subproblems, {counts["feasible"]:,} were feasible; {counts["both_timings"]} produced
both ordered peak lists within tolerance. Of those, {counts["both_heights"]} also
matched both peak heights on both events within the larger of 5 pmol/L and 10% of
the event's insulin rise. Counts can include repeat coefficient vectors.</p>
{refined_text}{table}
<img src="split-capacity.png" alt="Timing and whole-curve fits on the two
fitting meals using measured glucose"><p>Both plotted vectors were fitted directly
to these two schedules. The vector that recovers their peak timing has a direct
excess-glucose gain of {audit["best"]["parameters"]["i_glucose"]:g}. The fasting
term still depends on glucose. Other coefficients outside the profiled grid could
give different trade-offs. <a href="capacity.json">Peak-capacity results</a></p>"""


def restart_section(root: Path, plan: dict, result: dict) -> str:
    """Separate the original joint loss from the conditional insulin refits."""
    restarts = sealed_read(root / "original-restarts.json")
    replay = sealed_read(root / "restart-peaks.json")
    if (
        restarts["source_plan"] != plan["prior_plan"]
        or restarts["used_official_data"]
        or replay["summary"] != result["artifact_sha256"]
        or replay["selection_changed"]
        or replay["refitted"]
    ):
        raise ValueError("Different source for the restart comparisons")
    rows = []
    for fold, d in sorted(restarts["decisions"].items()):
        rows.append(
            [
                fold,
                d["winner"].replace("_", " "),
                number(d["archived"], 6),
                number(d["best"], 6),
                number(d["improvement_pct"], 5) + "%",
            ]
        )
    table = _table(
        [
            "Fold",
            "Chosen restart",
            "Original joint loss",
            "Best joint loss",
            "Improvement",
        ],
        rows,
    )
    names = [k for k, v in result["groups"].items() if v == "meal_only"]
    means = [
        np.mean([restarts["omitted"][i][k]["full_nmse"] for i in names])
        for k in ("archived", "best")
    ]
    successes = []
    for signal in SIGNALS:
        for vector in replay["matches"][signal]["both"]:
            obs = replay["vectors"][vector]["events"]
            successes.append(
                [
                    signal.capitalize(),
                    vector,
                    *[
                        f"{peaks_text(obs[i][signal]['1']['forecast'])} "
                        f"({obs[i]['role']})"
                        for i in EXAMPLES
                    ],
                ]
            )
    audit = _table(
        ["Glucose signal", "Vector", "45 g + 45 g", "30 g + 60 g"], successes
    )
    return f"""<h2>Can the original joint loss improve?</h2>
<p>We repeated the previous three-target fit, starting at its saved coefficients
or halving or doubling its insulin and secretion time constants. These runs kept
the prior loss, training events and bounds. Omitted meal-only three-target NMSE
averaged {means[0]:.4f} before and {means[1]:.4f} after selecting the lowest
joint fitting loss in each fold.</p>{table}
<p><a href="original-restarts.json">Original-objective restarts</a></p>
<h3>Did any measured-glucose restart also pass both schedules?</h3>
<p>We replayed all {len(replay["vectors"])} measured-glucose restart vectors on
both diagnostic schedules and also checked at fourfold integration resolution.
{len(replay["matches"]["measured"]["both"])} shared vectors passed both ordered peak
lists with measured glucose and {len(replay["matches"]["simulated"]["both"])} did
with simulated glucose. The table records the role of each event for the vector
that produced it. This retrospective scan did not change the selected coefficients.
<a href="restart-peaks.json">All restart peak lists</a></p>{audit}"""


def render(root: Path) -> Path:
    """Report both diagnostic and autonomous whole-event measurements."""
    result, plan, choices = [
        sealed_read(root / name)
        for name in ("summary.json", "plan.json", "choices.json")
    ]
    if (
        result["official_validation_accessed"]
        or result["test_accessed"]
        or result["plan"] != plan["artifact_sha256"]
        or result["choices"] != choices["artifact_sha256"]
        or choices["plan"] != result["plan"]
        or choices["decisions"]
        != {k: v["artifact_sha256"] for k, v in result["decisions"].items()}
    ):
        raise ValueError("Require the locked public-training experiment")
    curves = read_curves(root, result)
    plot(curves, root / "split-insulin.png")
    omitted = aggregate(result, "omitted", "measured", "measured")
    autonomous = aggregate(result, "omitted", "measured", "simulated")
    budgets = []
    rows = []
    for fold, dec in sorted(result["decisions"].items()):
        for source in ("simulated", "measured"):
            label = dec["winners"][source]
            starts = dec["starts"][source]
            winner = starts[label]
            budgets.extend(x["status"] for x in starts.values())
            rows.append(
                [
                    fold,
                    source.capitalize(),
                    label,
                    number(winner["archived_objective"], 5),
                    number(winner["objective"], 5),
                    " / ".join(number(x["objective"], 5) for x in starts.values()),
                    sum(x["nfev"] for x in starts.values()),
                ]
            )
    starts = _table(
        [
            "Fold",
            "Glucose in fit",
            "Chosen start",
            "Original loss",
            "Chosen loss",
            "Final loss at each start",
            "Residual evaluations",
        ],
        rows,
    )
    conditions = ", ".join(
        f"{n} {k.replace('_', ' ')}" for k, n in sorted(Counter(budgets).items())
    )
    dest = root / "REPORT.html"
    dest.write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can the insulin equation recover both meal peaks?</title>
<style>body{{max-width:1080px;margin:2rem auto;padding:0 1.25rem;
color:#20313b;font:16px/1.55 system-ui,sans-serif}}h1,h2{{line-height:1.2}}
p{{max-width:90ch}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;
font-size:.88rem}}td,th{{text-align:left;vertical-align:top;padding:.45rem .65rem;
border-bottom:1px solid #d0dada}}th{{background:#eaf1ef}}
img{{max-width:100%;height:auto}}figure{{margin:1.5rem 0}}
summary{{cursor:pointer}}details{{margin:1rem 0}}a{{color:#076768}}</style>
<h1>Can the fitted insulin equation recover both split-meal peaks?</h1>
<p>A direct fit to the two split meals found one shared vector that produces both
peak lists with measured glucose. Its late insulin levels deviate from the
observations. The eight-event fits test whether the peaks transfer beyond those
two schedules.</p>
<p>On the two omitted split meals with two prominent observed peaks, the coefficients
fitted using measured glucose recovered the full insulin peak list on
<strong>{omitted["peaks_pass"]}/{omitted["peak_examples"]}</strong> schedules with
measured glucose supplied. Restoring the model's own glucose trajectory gave
<strong>{autonomous["peaks_pass"]}/{autonomous["peak_examples"]}</strong>.
The complete list requires the observed peak count and each peak time within 10
minutes, using 10 pmol/L prominence.</p>
<h2>Why refit the same equation?</h2>
<p>The earlier experiment fitted up to 18 shared coefficients jointly to glucose,
insulin and disposal, including meal timing, insulin rise and recovery, and fasting.
That experiment used SciPy bounded least squares in the small-model runner.
Orion's production fitting pipeline is a separate implementation. All four revised
secretion fits reported convergence, using 403 to 752 of 1,200 allowed residual
evaluations each. A fourfold finer integration grid reproduced the retention
decisions. Convergence and grid agreement leave open whether other starting points
reduce the same loss and whether fitting insulin with measured glucose makes the two
peaks easier to recover.</p>
<p>Here only coefficients in the revised secretion equation can change. One fit uses
glucose from the original model; the other receives the measured glucose
trajectory on the same eight fitting events. They use the same insulin objective,
coefficient bounds, starts and evaluation allowance. Measured-glucose replays use
a target throughout the event and serve as diagnostics. Autonomous forecasts
supply the model's own glucose at every step after initialization. The same
four rotations of previously studied public training events are used throughout.</p>
<h2>Whole-event results</h2>{comparison(result)}
<p>Peak counts refer to 45 g + 45 g and 30 g + 60 g. Each appears in two fitting
cohorts, once in selection and once in omitted assessment. NMSE averages all
meal-only event/fold combinations. The three-target score requires autonomous
forecasts of glucose, insulin and disposal.</p>
<figure><img src="split-insulin.png" alt="Measured and model-generated insulin on
the two omitted split meal schedules with measured or simulated glucose as input">
<figcaption>Each column shows the same omitted schedule and fold. Switching rows
changes only the glucose signal supplied to each fitted insulin equation.</figcaption>
</figure>
<h2>Which individual peaks were reproduced?</h2>
<h3>Omitted schedules</h3>{schedule_table(result, "omitted")}
<details><summary>Selection schedules</summary>
{schedule_table(result, "selection")}</details>
<details><summary>Fitting schedules in each fold</summary>
{schedule_table(result, "fit")}</details>
{capacity_section(root, result)}
{restart_section(root, plan, result)}
<h2>Insulin-only fitting losses</h2>{starts}
<p>The solver reported {conditions}. The loss columns compare
the original and refitted coefficients under each row's glucose signal and
insulin objective. A lower loss can coexist with an extra or missing peak.
Finite local restarts give no bound on the best loss over all feasible coefficients.</p>
<p><a href="plan.json">Registered comparison</a> · <a href="choices.json">Frozen
choices</a> · <a href="summary.json">All event scores</a></p></html>""",
        encoding="utf-8",
    )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(render(parser.parse_args().root))
