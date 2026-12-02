"""Display peak and recovery checks for the shared T2 insulin equation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_t2_conditional_insulin_fit import EXAMPLES
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.t2_meal_revision_fits import MEAL

DEFAULT = Path("output/t2-peak-recovery-fit-v1")
ARMS = (
    ("simulated_parent", "simulated", "Starting coefficients, autonomous"),
    ("simulated_control", "simulated", "Control, autonomous"),
    ("simulated_targeted", "simulated", "Targeted, autonomous"),
    ("measured_parent", "measured", "Starting coefficients, measured glucose"),
    ("measured_control", "measured", "Control, measured glucose"),
    ("measured_targeted", "measured", "Targeted, measured glucose"),
    (
        "measured_control",
        "simulated",
        "Measured-glucose control, replayed autonomously",
    ),
    ("measured_targeted", "simulated", "Measured-glucose fit, replayed autonomously"),
)
COLORS = ("#186b77", "#955014", "#6f59a2", "#536759")
STYLES = ("--", "-.", ":", "--")
STYLE = """body{max-width:1100px;margin:2rem auto;padding:0 1.25rem;
color:#20313b;font:16px/1.55 system-ui,sans-serif}h1,h2{line-height:1.22}
p{max-width:90ch}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;
font-size:.88rem}td,th{text-align:left;vertical-align:top;padding:.4rem .6rem;
border-bottom:1px solid #ccd9d9}th{background:#eaf1ef}img{width:100%;height:auto}
figure{margin:1.4rem 0}details{margin:1rem 0}summary{cursor:pointer}a{color:#076768}"""


def plot_split_curves(curves: dict, path: Path) -> None:
    """Show insulin for both schedules and magnify the final hour on its own axes."""
    fig = Figure(figsize=(10.3, 6.4), layout="constrained")
    axes = fig.subplots(2, 2, sharey="row")
    expected = tuple(curves[next(iter(EXAMPLES))]["predictions"])
    for col, (event, title) in enumerate(EXAMPLES.items()):
        curve = curves[event]
        t = np.asarray(curve["time"], dtype=float)
        observed = np.asarray(curve["observed"], dtype=float)
        if tuple(curve["predictions"]) != expected:
            raise ValueError("Compared schedules must contain the same forecasts")
        if (
            t.ndim != 1
            or len(t) < 2
            or observed.shape != t.shape
            or not np.all(np.isfinite(t))
            or not np.all(np.diff(t) > 0)
            or not np.all(np.isfinite(observed))
        ):
            raise ValueError("Invalid observation or time grid")
        for row, ax in enumerate(axes[:, col]):
            mask = (t >= t[-1] - 60) if row else np.ones(t.size, dtype=bool)
            if not row and "meal" in curve:
                for start, end in meal_intervals(t, curve["meal"]):
                    ax.axvspan(start, end, color="#e7ede3", lw=0)
            ax.plot(t[mask], observed[mask], lw=2, color="#1b2a39", label="Observed")
            for i, (label, values) in enumerate(curve["predictions"].items()):
                y = np.asarray(values, dtype=float)
                if y.shape != t.shape or not np.all(np.isfinite(y)):
                    raise ValueError("Invalid insulin forecast")
                ax.plot(
                    t[mask], y[mask], lw=1.7, color=COLORS[i], ls=STYLES[i], label=label
                )
            if row == 0:
                ax.set_title(title, loc="left")
            else:
                ax.set_xlabel("Time (min)")
            if not col:
                ax.set_ylabel("Final hour (pmol/L)" if row else "Insulin (pmol/L)")
            ax.grid(axis="y", alpha=0.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncols=min(3, len(labels)),
        loc="outside upper center",
        frameon=False,
    )
    fig.savefig(path, dpi=150)


def format_peaks(times: list[float], heights: list[float]) -> str:
    """Pair each actual local maximum's time with its computed concentration."""
    return (
        ", ".join(
            f"{time:g} ({height:.1f})"
            for time, height in zip(times, heights, strict=True)
        )
        or "None"
    )


def records(result: dict, role: str, arm: str, signal: str, *, splits: bool) -> list:
    """Count each event in its own fold and compare the same event set across arms."""
    return [
        event["scores"][arm][signal]
        for cohort in result["events"][role].values()
        for name, event in cohort.items()
        if (name in EXAMPLES if splits else result["groups"][name] == "meal_only")
    ]


def count(rows: list, field: str) -> str:
    """Exclude an unassessable event from both numerator and denominator."""
    values = [row[field] for row in rows if row[field] is not None]
    return f"{sum(values)}/{len(values)}"


def role_table(result: dict, role: str) -> str:
    rows = []
    for arm, signal, label in ARMS:
        split = records(result, role, arm, signal, splits=True)
        meals = records(result, role, arm, signal, splits=False)
        rows.append(
            [
                label,
                count(split, "peak_pass"),
                count(split, "height_pass"),
                count(split, "recovery_pass"),
                count(split, "peak_recovery_pass"),
                count(meals, "peak_recovery_pass"),
                f"{np.mean([s['insulin_nmse'] for s in meals]):.5f}",
                f"{np.mean([s['full_nmse'] for s in meals]):.5f}"
                if signal == "simulated"
                else "—",
            ]
        )
    return _table(
        [
            "Fit and replay",
            "Split peak times",
            "Split peak heights",
            "Split recovery",
            "Split joint",
            "All meal-only joint",
            "Insulin NMSE",
            "Three-target NMSE",
        ],
        rows,
    )


def read_split(root: Path, result: dict) -> tuple[dict, list]:
    """Match saved curves to the split event, fold, choices, and signed final error."""
    curves, rows = {}, []
    for event, label in EXAMPLES.items():
        item = sealed_read(root / "curves" / f"{event}.json")
        fold = item["fold"]
        if item["event"] != event or item["choices"] != result["choices"]:
            raise ValueError("Curve does not match the locked event and choices")
        actual = np.asarray(item["observed"]["I"])
        t = np.asarray(item["time"])
        rec = result["events"]["omitted"][fold][event]
        obs = rec["observed"]
        rows.append(
            [
                label,
                fold,
                "Observed",
                format_peaks(obs["peaks"], obs["peak_heights"]),
                f"{actual[-1]:.1f}",
                "—",
                "—",
            ]
        )
        plotted = {}
        for arm, signal, name in ARMS:
            score = rec["scores"][arm][signal]
            y = np.asarray(item["insulin"][arm][signal])
            delta = y - actual
            np.testing.assert_allclose(
                [
                    delta[-1],
                    delta[-1] - np.interp(t[-1] - 60, t, delta),
                    np.sqrt(np.mean(delta[1:] ** 2)),
                ],
                [score["end_level_error"], score["late_change_error"], score["rmse"]],
                atol=1e-7,
                rtol=1e-8,
            )
            if arm in ("simulated_control", "simulated_targeted", "measured_targeted"):
                rows.append(
                    [
                        label,
                        fold,
                        name,
                        format_peaks(score["peaks"], score["peak_heights"]),
                        f"{y[-1]:.1f}",
                        f"{delta[-1]:+.1f}",
                        f"{score['late_change_error']:+.1f}",
                    ]
                )
                if name != "Measured-glucose fit, replayed autonomously":
                    plotted[name] = y
        curves[event] = {
            "time": t,
            "observed": actual,
            "meal": item["inputs"][MEAL],
            "predictions": plotted,
        }
    return curves, rows


def verified(root: Path) -> tuple[dict, dict]:
    """Bind every reported fold to the locked comparison and event roles."""
    plan, choices, summary = [
        sealed_read(root / name)
        for name in ("plan.json", "choices.json", "summary.json")
    ]
    if (
        summary["official_validation_accessed"]
        or summary["test_accessed"]
        or summary["plan"] != plan["artifact_sha256"]
        or summary["plan"] != choices["plan"]
        or summary["choices"] != choices["artifact_sha256"]
        or choices["decisions"]
        != {k: v["artifact_sha256"] for k, v in summary["decisions"].items()}
    ):
        raise ValueError("Require the locked public training experiment")
    for fold, panel in plan["panels"].items():
        for role, field in (
            ("fit", "fit_ids"),
            ("selection", "selection_ids"),
            ("omitted", "assessment_ids"),
        ):
            if set(panel[field]) != set(summary["events"][role][fold]):
                raise ValueError("A reported schedule has the wrong fold or role")
    return plan, summary


def matches_after_early_peak(metrics: dict) -> bool:
    """Test whether the second and third maxima match, keeping the extra peak."""
    if len(metrics["observed"]) != 2 or len(metrics["forecast"]) != 3:
        return False
    timing = np.subtract(metrics["forecast"][1:], metrics["observed"])
    height = np.subtract(metrics["forecast_heights"][1:], metrics["observed_heights"])
    lag = metrics["lag"]
    return bool(
        np.max(abs(timing)) <= 10
        and np.max(abs(height)) <= metrics["height_tolerance"]
        and lag is not None
        and abs(lag - metrics["observed_lag"]) <= 10
        and abs(metrics["endpoint_error"]) <= 5
        and abs(metrics["late_change_error"]) <= 5
    )


def capacity_section(root: Path, split: dict) -> str:
    """Report only completed shared-vector tests, separately from omitted forecasts."""
    path = root / "capacity.json"
    if not path.exists():
        return ""
    audit = sealed_read(path)
    if (
        audit["events"] != list(EXAMPLES)
        or not audit["observed_glucose_input"]
        or audit["used_for_model_selection"]
        or audit["global_infeasibility_established"]
    ):
        raise ValueError("Require a separate conditional two-event capacity check")
    best = audit["best"]
    previous = next(x for x in audit["candidates"] if x["mode"] == "archived_positive")
    examples = {"Previous peak fit": previous, "Current shared fit": best}
    extra = audit.get("best_paired_with_extra")
    near_miss = ""
    if extra and extra["parameters"] != best["parameters"]:
        examples["Fit to the two observed peaks"] = extra
        if all(
            matches_after_early_peak(m)
            for grid in ("native", "fine")
            for m in extra[grid].values()
        ):
            early = [
                next(
                    x
                    for x in extra["fine_local_maxima"][e]
                    if x["time"] == extra["fine"][e]["forecast"][0]
                )
                for e in EXAMPLES
            ]
            t1, t2 = (x["time"] for x in early)
            early_times = (
                f"at minute {t1:g} on both schedules"
                if t1 == t2
                else f"at minutes {t1:g} and {t2:g}, respectively"
            )
            weaker = extra["fine"]["train_010"]
            predicted_gap = -np.diff(weaker["forecast_heights"][-2:]).item()
            observed_gap = -np.diff(weaker["observed_heights"]).item()
            near_miss = f"""<p><strong>One vector matched the timing and height of
both observed peaks, the dominant lag, the final level and the final-hour change
on both meals.</strong> It also produced an extra peak {early_times}. The two
prominences were {early[0]["prominence"]:.1f} and {early[1]["prominence"]:.1f}
pmol/L, above the 10 pmol/L threshold. The complete peak-count criterion failed
at both integration resolutions. On 30 g + 60 g the first of the two matched peaks
exceeded the second by {predicted_gap:.4f} pmol/L on the fine grid, versus
{observed_gap:.2f} observed. This narrow margin makes the predicted dominant lag
sensitive to small changes in peak height.</p>"""
            changes = extra["early_peak_changes"]
            changes_table = _table(
                [
                    "Meal",
                    "From peak to trough (min)",
                    "Observed change",
                    "Predicted change",
                    "Meal contribution",
                    "Glucose contribution",
                    "Background contribution",
                ],
                [
                    [
                        label,
                        f"{changes[e]['peak_time']:g} to {changes[e]['trough_time']:g}",
                        f"{changes[e]['observed_change']:+.2f}",
                        f"{changes[e]['predicted_change']:+.2f}",
                        *(
                            f"{changes[e]['changes'][k]:+.3f}"
                            for k in ("meal", "glucose", "background")
                        ),
                    ]
                    for e, label in EXAMPLES.items()
                ],
            )
            near_miss += f"""<p>After the extra peak, measured insulin rose while
the model predicted a fall. In this fitted equation the contribution from meal
appearance fell more rapidly than delayed glucose stimulation rose. The table
decomposes the predicted change over this interval in pmol/L.</p>{changes_table}"""
    plot, rows = {}, []
    passed = {}
    for group in ("native", "fine"):
        passed[group] = all(
            all(best["checks"][group][event].values()) for event in EXAMPLES
        )
    for event, label in EXAMPLES.items():
        curve = best["curves"][event]
        t, obs = np.asarray(curve["time"]), np.asarray(curve["observed"])
        np.testing.assert_array_equal(t, split[event]["time"])
        np.testing.assert_allclose(obs, split[event]["observed"])
        for name, candidate in examples.items():
            score = candidate["fine"][event]
            y = np.asarray(candidate["curves"][event]["predicted"])
            np.testing.assert_allclose(
                y[-1] - obs[-1], score["endpoint_error"], atol=1e-7
            )
            rows.append(
                [
                    label,
                    name,
                    format_peaks(score["observed"], score["observed_heights"]),
                    format_peaks(score["forecast"], score["forecast_heights"]),
                    f"{score['lag'] - score['observed_lag']:+.0f}",
                    f"{score['endpoint_error']:+.1f}",
                    f"{score['late_change_error']:+.1f}",
                ]
            )
        plot[event] = {
            "time": t,
            "observed": obs,
            "meal": split[event]["meal"],
            "predictions": {
                name: c["curves"][event]["predicted"] for name, c in examples.items()
            },
        }
    plot_split_curves(plot, root / "two-event-insulin.png")
    verdict = (
        "One shared coefficient vector passed all five checks on both schedules "
        "at both integration resolutions."
        if all(passed.values())
        else "The highest-ranked shared vector missed at least one check across the "
        "two schedules or integration resolutions. Feasibility elsewhere in the "
        "equation's parameter space remains open."
    )
    lp = audit["recovery_lp"]
    tab = _table(
        [
            "Meal",
            "Coefficients",
            "Observed peaks, min (pmol/L)",
            "Fitted peaks, min (pmol/L)",
            "Lag error (min)",
            "Final error",
            "Final-hour change error",
        ],
        rows,
    )
    return f"""<h2>Can one vector fit the two split meals directly?</h2>
<p><strong>{verdict}</strong> This separate search deliberately fitted both schedules
together using their measured glucose. It tests what the equation can express under
those conditions. Each fitted vector applies to both meals. The table uses the
finer grid and reports signed insulin errors in pmol/L.</p>{near_miss}{tab}
<figure><img src="two-event-insulin.png" alt="Insulin with one shared coefficient
vector fitted directly on both split meals, including both final hours"></figure>
<p>With meal-appearance time fixed at {audit["fixed_meal_time_minutes"]:.1f} min,
the linear program tested {lp["profiles"]:,} choices of the other profiled
coefficients. Of those, {lp["recovery_feasible"]} admitted gains meeting both
late-recovery bounds on both schedules. A feasible set of gains can still
produce an extra early peak or lose the later peak. The local search found
{audit["joint_passes"]} vectors satisfying all checks at both grid resolutions.
<a href="capacity.json">Two-schedule search, vectors and checks</a></p>"""


def grid_section(root: Path, result: dict) -> str:
    """Count changed verdicts under finer integration after the choices froze."""
    grid = sealed_read(root / "grid.json")
    if (
        grid["summary"] != result["artifact_sha256"]
        or grid["test_accessed"]
        or grid["official_validation_accessed"]
    ):
        raise ValueError("Finer-grid replay does not match the public training results")
    gates = [s for fold in grid["selection_gates"].values() for s in fold.values()]
    scores = [
        s
        for values in grid["events"]["omitted"].values()
        for signals in values.values()
        for s in signals.values()
    ]
    gate_changes = sum(bool(s["changed_checks"]) for s in gates)
    changed = sum(bool(s["changed_checks"]) for s in scores)
    replays = grid.get("double_peak_restart_replays", {})
    repeat = ""
    if replays:
        restarts = [r for fold in replays.values() for r in fold.values()]
        passes = sum(
            any(
                all(q["peak_recovery_pass"] for q in e["signals"][signal].values())
                for e in r["events"].values()
                for signal in ("measured", "simulated")
            )
            for r in restarts
        )
        repeat = f"""Across all {len(restarts)} fitting restarts, {passes} coefficient
vectors passed the joint check on either difficult split meal using either
glucose input at both resolutions. This retrospective check used the two
schedules across fitting, selection and omitted roles."""
    return f"""<p>Repeating the simulations with {grid["refinement_factor"]} times
as many integration steps per observation changed {gate_changes}/{len(gates)}
selection decisions or their component checks and {changed}/{len(scores)}
sets of omitted-event feature verdicts. {repeat}
<a href="grid.json">Finer-grid replay</a></p>"""


def render(root: Path) -> Path:
    """Generate the local scientific report from the completed training receipts."""
    plan, result = verified(root)
    curves, detail = read_split(root, result)
    plot_split_curves(curves, root / "omitted-insulin.png")
    summary = {}
    for arm in ("control", "targeted"):
        key = "simulated_" + arm
        split = records(result, "omitted", key, "simulated", splits=True)
        meals = records(result, "omitted", key, "simulated", splits=False)
        summary[arm] = (
            count(split, "peak_recovery_pass"),
            np.mean([s["insulin_nmse"] for s in meals]),
            sum(
                d["acceptance"][key]["all_criteria"]
                for d in result["decisions"].values()
            ),
        )
    a, b = summary["control"], summary["targeted"]
    restored = [
        np.mean(
            [
                s["insulin_nmse"]
                for s in records(
                    result, "omitted", f"measured_{mode}", "simulated", splits=False
                )
            ]
        )
        for mode in ("control", "targeted")
    ]
    transitions = {
        role: [
            count(
                records(result, role, "simulated_" + mode, "simulated", splits=False),
                "peak_recovery_pass",
            )
            for mode in ("control", "targeted")
        ]
        for role in ("fit", "selection", "omitted")
    }
    table = _table(
        [
            "Meal",
            "Omitted in",
            "Fit and replay",
            "Peak time in min (height in pmol/L)",
            "Final insulin",
            "Final error",
            "Final-hour change error",
        ],
        detail,
    )
    sections = {
        role: role_table(result, role) for role in ("fit", "selection", "omitted")
    }
    nfold = len(result["decisions"])
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Insulin peaks and late recovery on T2 meal schedules</title>
<style>{STYLE}</style>
<main><h1>Can the same insulin equation reproduce the peaks and the recovery?</h1>
<p>On the two omitted split meals, the autonomous fit with explicit recovery and
peak penalties passed their joint check on <strong>{b[0]}</strong> schedules,
against <strong>{a[0]}</strong> for the matched control. Mean insulin NMSE across
the ten omitted meal-only events was <strong>{b[1]:.5f}</strong> for the targeted
fit and <strong>{a[1]:.5f}</strong> for the control. On the separate selection
events, {b[2]}/{nfold} targeted fits and {a[2]}/{nfold} controls met the
full model acceptance criteria.</p>
<p>The equations stayed fixed. Each fit started from the previous insulin-only fit
for its glucose source. Control continued the prior loss. Targeted fitting also
penalized errors in insulin rise, terminal level and final-hour change, and
encouraged peaks to rise above their shoulders and the intervening trough.
Both received three starts and the same limit of {plan["budget_per_start"]:,}
residual evaluations per start. Each fold used eight events to fit the coefficients,
four to assess acceptance and four to measure omitted-event performance. All
were previously studied public training events.</p>
<h2>What happened on each omitted split meal?</h2>
<figure><img src="omitted-insulin.png" alt="Observed and predicted insulin on
the 45 plus 45 and 30 plus 60 gram meal schedules, with a final-hour detail below">
<figcaption>Shading marks meal delivery. Autonomous forecasts compute glucose
throughout the event. The measured-glucose diagnostic supplies the recorded glucose
trajectory to the insulin equation.</figcaption></figure>
<p>The two omitted forecasts came from different folds. Parentheses show the
insulin level at each actual local maximum. Errors are prediction minus observation
in pmol/L. Final-hour change is the final value minus the value 60 minutes earlier.
</p>{table}
<h2>Did the changes carry beyond the fitting events?</h2>
<p>Across meal-only events, the joint insulin check changed from
<strong>{transitions["fit"][0]} to {transitions["fit"][1]}</strong> on fitting
events, {transitions["selection"][0]} to {transitions["selection"][1]} on selection
events and {transitions["omitted"][0]} to {transitions["omitted"][1]} on omitted
events for the matched autonomous fits. For coefficients fitted with measured
glucose and then replayed autonomously, omitted insulin NMSE was
{restored[0]:.5f} for the control and {restored[1]:.5f} for the targeted fit.</p>
<p>The first four checks in each row cover the two split schedules above. Across
folds each schedule occurs twice in fitting, once in selection and once in omitted
assessment. The last three columns cover every meal-only event in that role.
NMSE is an equally weighted mean over event/fold combinations. Three-target NMSE
averages glucose, insulin and disposal and requires autonomous forecasts.</p>
<p>Peak times require the observed count of peaks of prominence at least 10 pmol/L
and ordered times within 10 min. The individual height tolerance is the larger of
5 pmol/L and 10% of the observed insulin rise. Recovery requires both final-level
and final-hour-change errors within 5 pmol/L. The joint check also requires the
dominant glucose and insulin peaks and their lag to meet the timing criterion.</p>
<h3>Omitted events</h3>{sections["omitted"]}
<details><summary>Fitting events</summary>{sections["fit"]}</details>
<details><summary>Selection events</summary>{sections["selection"]}</details>
{grid_section(root, result)}
{capacity_section(root, curves)}
<p><a href="plan.json">Experiment plan</a> ·
<a href="choices.json">Frozen fold choices</a>
· <a href="summary.json">All event scores and acceptance checks</a></p></main></html>"""
    dest = root / "REPORT.html"
    dest.write_text(doc, encoding="utf-8")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(render(parser.parse_args().root))
