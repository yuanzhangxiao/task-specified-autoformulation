"""Render training-event forecasts and the evidence behind each saturation decision."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_t2_saturating_meal as run
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_t2_peak_recovery_fit import EXAMPLES, MEAL, STYLE, plot_split_curves

LABELS = {
    "linear": "Linear",
    "saturate_meal": "Meal saturation",
    "saturate_glucose": "Glucose saturation",
    "automatic": "Automatic choice",
    "retain_linear": "Keep linear",
}


def verified(root: Path):
    """Check the training receipts before attributing any result to a choice."""
    plan, choices, summary = [
        sealed_read(root / f"{k}.json") for k in ("plan", "choices", "summary")
    ]
    if (
        summary["protocol"] != run.PROTOCOL
        or summary["official_validation_accessed"]
        or summary["test_accessed"]
        or choices["plan"] != plan["artifact_sha256"]
        or summary["plan"] != choices["plan"]
        or summary["choices"] != choices["artifact_sha256"]
        or plan["panels"].keys() != choices["decisions"].keys()
        or plan["panels"].keys() != summary["decisions"].keys()
    ):
        raise ValueError("Expected frozen public training experiment and choices")
    nominations = {}
    for fold, split in plan["panels"].items():
        d = sealed_read(root / "decisions" / f"{fold}.json")
        n = sealed_read(root / "nominations" / f"{fold}.json")
        if (
            d["artifact_sha256"] != choices["decisions"][fold]
            or d["plan"] != choices["plan"]
            or n["inputs"]["plan"] != choices["plan"]
            or d["nomination_receipt"] != n["artifact_sha256"]
            or d["nomination"] != n["value"]["decision"]
            or n["value"]["fitting_ids"] != split["fit_ids"]
            or any(d[k] != v for k, v in split.items())
            or {k: v for k, v in d.items() if k != "events"}
            != summary["decisions"][fold]
            or (d["chosen_arm"], d["reason"])
            != run.choose(d["nomination"], d["selection"])
        ):
            raise ValueError("Decision or nomination differs from its frozen fold")
        nominations[fold] = n["value"]
    return plan, summary, nominations


def events_for(summary: dict, role: str, arm: str, group: str = "meal_only"):
    """Resolve the data-dependent arm separately in each fold."""
    return [
        event["scores"][
            summary["decisions"][fold]["chosen_arm"] if arm == "automatic" else arm
        ]
        for fold, items in summary["events"][role].items()
        for i, event in items.items()
        if group == "all" or summary["groups"][i] == group
    ]


def panels(summary: dict, role: str, group: str) -> str:
    rows = []
    for arm in (*run.ARMS, "automatic"):
        events = events_for(summary, role, arm, group)
        row = [LABELS[arm], len(events)]
        for k in ("insulin_nmse", "full_nmse"):
            row.append(f"{np.mean([e[k] for e in events]):.5f}")
        for k in ("peak_pass", "joint_timing", "recovery_pass", "peak_recovery_pass"):
            valid = [e[k] for e in events if e[k] is not None]
            row.append(f"{sum(valid)}/{len(valid)}")
        rows.append(row)
    return _table(
        [
            "Policy",
            "Schedules",
            "Insulin NMSE",
            "Three-target NMSE",
            "Prominent peak times",
            "Dominant peaks and lag",
            "Recovery",
            "Peaks, lag, heights and recovery",
        ],
        rows,
    )


def nomination_section(summary: dict, nominations: dict) -> str:
    decisions, details = [], []
    for fold, n in nominations.items():
        d = summary["decisions"][fold]
        chosen = d["selection"][
            n["decision"] if n["decision"] in run.ARMS else "linear"
        ]
        decisions.append(
            [
                fold,
                ", ".join(LABELS[k] for k in n["supported_edits"]) or "None",
                LABELS[d["nomination"]],
                f"{d['selection']['linear']['insulin_nmse']:.5f}",
                f"{chosen['insulin_nmse']:.5f}",
                LABELS[d["chosen_arm"]],
                d["reason"],
            ]
        )
        for arm, x in n["terms"].items():
            details.append(
                [
                    fold,
                    LABELS[arm],
                    f"{x['events_with_lower_mse']}/{x['informative_events']}",
                    f"{x['mean_paired_mse_reduction_informative']:.2f}",
                    f"{x['paired_standard_error_informative']:.2f}"
                    if x["paired_standard_error_informative"] is not None
                    else "—",
                    f"{x['mean_candidate_mse']:.2f}",
                    "Yes" if x["supported"] else "No",
                ]
            )
    tab = _table(
        [
            "Fold",
            "Supported edits",
            "Nominated",
            "Selection insulin NMSE, linear",
            "Selection insulin NMSE, nominee or linear",
            "Kept",
            "Reason",
        ],
        decisions,
    )
    inner = _table(
        [
            "Fold",
            "Profiled term",
            "Improved / informative fitting events",
            "Mean paired MSE reduction",
            "Paired standard error",
            "Mean candidate MSE, all fitting events",
            "Supported",
        ],
        details,
    )
    return f"""<h2>How the runtime chose each equation</h2>
<p>The registered edit replaces a nonnegative drive <i>x</i> with
<i>x</i>/(1 + <i>b x</i>), 0 ≤ <i>b</i> ≤ 16. Setting <i>b</i> = 0 restores the
original function. The T2 adapter exposes two eligible terms, meal appearance and
positive glucose stimulation before the secretion delay. Their gains are refitted.
The five differential states and their connections are shared by all three models.</p>
<p>The algorithm profiled each edit and its linear gain-only control. It used seven
fitting schedules to choose gain and curvature and scored that change on the eighth,
rotating the scored event. The original parent coefficients used all eight schedules.
An edit needed lower MSE on most informative events (at least two), a mean paired
reduction exceeding one descriptive standard error, and lower overall MSE than
the frozen parent. The supported edit with the lowest mean event MSE was nominated.
These thresholds are experimental design choices.</p>{tab}
<p>Four separate selection events then compared the nominee with the linear
fit. Keeping it required lower insulin NMSE, no increase in three-target NMSE,
and preservation of qualification and the number of events passing the joint peak
and recovery checks.</p><details><summary>Fitting evidence for both terms</summary>
{inner}</details>"""


def peak_list(times, heights) -> str:
    return ", ".join(f"{t:.0f} ({v:.1f})" for t, v in zip(times, heights, strict=True))


def omitted_plots(root: Path, summary: dict) -> str:
    curves, table = {}, []
    for event, title in EXAMPLES.items():
        (fold,) = [
            f for f, events in summary["events"]["omitted"].items() if event in events
        ]
        e = summary["events"]["omitted"][fold][event]
        obs = e["observed"]
        table.append(
            [
                title,
                "Measured",
                peak_list(obs["peaks"], obs["peak_heights"]),
                f"{obs['lag_min']:+.0f}",
                "—",
                "—",
            ]
        )
        forecasts = {}
        for arm in run.ARMS:
            c = sealed_read(root / "curves" / fold / arm / f"{event}.json")
            if (
                c["event"] != event
                or c["arm"] != arm
                or c["choices"] != summary["choices"]
            ):
                raise ValueError("Forecast differs from frozen choice")
            if not forecasts:
                curves[event] = {
                    "time": c["time"],
                    "observed": c["observed"]["I"],
                    "meal": c["inputs"][MEAL],
                    "predictions": forecasts,
                }
            if (
                curves[event]["observed"] != c["observed"]["I"]
                or curves[event]["time"] != c["time"]
            ):
                raise ValueError("Arms must compare the same event and clock")
            score = e["scores"][arm]
            label = LABELS[arm]
            if arm == summary["decisions"][fold]["chosen_arm"]:
                label += " (automatic choice)"
            forecasts[LABELS[arm]] = c["predicted"]["I"]
            table.append(
                [
                    title,
                    label,
                    peak_list(score["peaks"], score["peak_heights"]),
                    f"{score['lag_min']:+.0f}" if score["lag_min"] is not None else "—",
                    f"{score['end_level_error']:+.2f}",
                    f"{score['late_change_error']:+.2f}",
                ]
            )
    plot_split_curves(curves, root / "omitted-split-meals.png")
    return _table(
        [
            "Meal",
            "Forecast",
            "Peak min (pmol/L)",
            "Insulin minus glucose peak (min)",
            "Final error (pmol/L)",
            "Final-hour change error (pmol/L)",
        ],
        table,
    )


def capacity_section(root: Path) -> str:
    cap = sealed_read(root / "capacity.json")
    if (
        cap["events"] != list(EXAMPLES)
        or cap["used_for_model_selection"]
        or not cap["measured_glucose_supplied"]
    ):
        raise ValueError("Separate two-schedule search expected")
    cases = {
        "Starting coefficients": cap["starting_vector"],
        "Linear": cap["arms"]["linear"]["best"],
        "Meal saturation": cap["arms"]["saturating"]["best"],
    }
    table, curves = [], {}
    for e, title in EXAMPLES.items():
        c = cases["Linear"]["curves"][e]
        curves[e] = {"time": c["time"], "observed": c["observed"], "predictions": {}}
        for label, v in cases.items():
            metrics = v["fine"][e]
            if (
                v["curves"][e]["time"] != c["time"]
                or v["curves"][e]["observed"] != c["observed"]
            ):
                raise ValueError(
                    "Two-event diagnostic curves must agree on observations"
                )
            curves[e]["predictions"][label] = v["curves"][e]["predicted"]
            table.append(
                [
                    title,
                    label,
                    f"{v['b']:.3g}",
                    peak_list(metrics["forecast"], metrics["forecast_heights"]),
                    f"{metrics['endpoint_error']:+.2f}",
                    f"{metrics['late_change_error']:+.2f}",
                    f"{metrics['rmse']:.2f}",
                ]
            )
    plot_split_curves(curves, root / "direct-split-meals.png")
    tab = _table(
        [
            "Meal",
            "Shared coefficients",
            "Curvature",
            "Peak min (pmol/L)",
            "Final error",
            "Final-hour change error",
            "Insulin RMSE",
        ],
        table,
    )
    linear, sat = [cap["arms"][a] for a in ("linear", "saturating")]

    def early(schedule, vector):
        first = vector["fine"][schedule]["forecast"][0]
        peak = next(x for x in vector["fine_maxima"][schedule] if x["time"] == first)
        return peak["prominence"]

    baseline_peak = early("train_010", cap["starting_vector"])
    control_peak = early("train_010", linear["best"])
    revised_peak = early("train_010", sat["best"])
    return f"""<h2>Can meal saturation fit both split meals directly?</h2>
<p>This independent search used both split-meal schedules for fitting and supplied
measured glucose over their full duration. The same coefficients applied to both meals.
The linear and saturating arms used {linear["evaluations"]:,} and {sat["evaluations"]:,}
forward evaluations respectively. Of {len(linear["fits"])} linear and {len(sat["fits"])}
saturating fits, {linear["joint_passes"]} and {sat["joint_passes"]} passed the joint
check on both schedules at both integration resolutions. The bounded search leaves
global feasibility open. On 30 g + 60 g, the extra early peak had prominence
{baseline_peak:.2f} pmol/L in the starting model, {control_peak:.2f} after the
linear refit and {revised_peak:.2f} with meal saturation available. The respective
two best fits retained peaks above the 10 pmol/L threshold. All errors in the
table are in pmol/L.</p>{tab}
<figure><img src="direct-split-meals.png" alt="Shared insulin coefficients fitted
with measured glucose on both split-meal schedules"></figure>
<p><a href="capacity.json">Two-event capacity search</a></p>"""


def synthetic_section(root: Path) -> str:
    sim = sealed_read(root / "synthetic.json")
    table = []
    for name, label in (
        ("linear", "Linear"),
        ("saturate_first", "First source saturated"),
        ("saturate_second", "Second source saturated"),
        ("aliased_first", "Indistinguishable sources"),
    ):
        v = sim["summary"][name]
        counts = v["decisions"]
        table.append(
            [
                label,
                sum(counts.values()),
                counts.get("retain_linear", 0),
                counts.get("saturate_first", 0),
                counts.get("saturate_second", 0),
                v["ties_both"],
                f"{v['mean_held_parent_mse']:.5f}",
                f"{v['mean_held_selected_mse']:.5f}",
            ]
        )
    tab = _table(
        [
            "Generating model",
            "Trials",
            "Keep linear",
            "Choose first",
            "Choose second",
            "Of these, tied terms",
            "Parent MSE, fresh events",
            "Selected MSE, fresh events",
        ],
        table,
    )
    return f"""<h2>Known synthetic controls</h2>
<p>The same nomination rule was applied to a separate synthetic system with two
nonnegative sources. When the two edits tied, a fixed name ordering chose which to
advance and both names remained on the shortlist. Here the generating law and
which terms are distinguishable are known.</p>{tab}
<p><a href="synthetic.json">Synthetic trials and fresh-event losses</a></p>"""


def start_check(root: Path, summary: dict) -> str:
    """Explain whether a nominee survived continuation from its curved MSE fit."""
    check = sealed_read(root / "profile-starts.json")
    if (
        check["plan"] != summary["plan"]
        or check["choices"] != summary["choices"]
        or check["used_for_main_decisions"]
        or check["omitted_events_scored"]
    ):
        raise ValueError("Expected independent fitting and selection diagnostic")
    rows = []
    for fold, models in check["trials"].items():
        for arm, fit in models.items():
            start = fit["profile"]
            rows.append(
                [
                    fold,
                    LABELS[arm],
                    f"{start['curvature']:.2f}",
                    f"{start['profile_mse']:.2f}",
                    f"{fit['start_objective']:.5f}",
                    f"{fit['selection']['start']['insulin_nmse']:.5f}",
                    f"{fit['solver_terminal']['curvature']:.3g}",
                    f"{fit['curvature']:.3g}",
                ]
            )
    tab = _table(
        [
            "Fold",
            "Arm",
            "Starting curvature",
            "Starting fit insulin MSE",
            "Starting full fitting objective",
            "Starting selection insulin NMSE",
            "Curvature at solver termination",
            "Retained curvature",
        ],
        rows,
    )
    return f"""<h3>Starting the nominee at positive curvature</h3>
<p>We repeated the refit in the nominating fold, starting at the best gain and
curvature for fitting-curve MSE. The nonzero curvature lowered the raw curve error
and increased the full objective, which also scores peaks and meal-response
features. The optimizer returned close to a linear response and retained the
linear incumbent. This post hoc check used fitting and selection data only.</p>
{tab}<p><a href="profile-starts.json">Starting vectors and loss components</a></p>"""


def render(root: Path) -> Path:
    plan, s, nominations = verified(root)
    output = root / "REPORT.html"
    table = panels(s, "omitted", "meal_only")
    split = omitted_plots(root, s)
    n_edited = sum(d["chosen_arm"] != "linear" for d in s["decisions"].values())
    nominated = sum(d["nomination"] != "retain_linear" for d in s["decisions"].values())
    improved_grid = sum(
        d["grid_selection_arm"] != d["chosen_arm"] for d in s["decisions"].values()
    )
    q = {
        a: sum(d["selection"][a]["qualified"] for d in s["decisions"].values())
        for a in run.ARMS
    }
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>T2 insulin response to meal and glucose</title>
<style>{STYLE}</style></head><body><main>
<h1>Does saturation improve split-meal insulin forecasts?</h1>
<p>The fitting evidence nominated a revision in {nominated}/{len(nominations)} folds.
The selection rule retained a nonlinear revision in {n_edited}/{len(nominations)}.
The experiment compares the policy with fitting each registered term across every fold.
The results use public training trajectories and a separate synthetic control.</p>
<h2>Autonomous forecasts on ten omitted meal-only schedules</h2>{table}
<p>Each schedule was omitted once. Each model computed its own glucose.
The joint check requires all prominent insulin peaks and their ordered times (±10 min),
per-peak levels (±5 pmol/L or 10% of observed rise, whichever is larger), dominant
glucose and insulin timing and their lag (±10 min), and both final insulin and its
final-hour change (±5 pmol/L). Insulin prominence must reach 10 pmol/L.
Full selection qualification also includes other targets, early meal response
and fasting. Linear, meal saturation and glucose saturation qualified in
{q["linear"]}, {q["saturate_meal"]} and {q["saturate_glucose"]} of four folds,
respectively.</p>
<details><summary>All 16 omitted intervention schedules</summary>
{panels(s, "omitted", "all")}</details>
<details><summary>Fitting and selection meals</summary>
<h3>Eight fitting schedules per fold</h3>{panels(s, "fit", "meal_only")}
<h3>Four selection schedules per fold</h3>{panels(s, "selection", "meal_only")}
</details>
{nomination_section(s, nominations)}{start_check(root, s)}
<h2>Two omitted split-meal forecasts</h2>{split}
<figure><img src="omitted-split-meals.png" alt="Autonomous insulin forecasts for
45 plus 45 grams and 30 plus 60 grams, with final-hour detail"></figure>
<p>The green bands show the meal inputs. Raising the integration resolution
fourfold changed {improved_grid} fold choices and {len(s["grid_changed_event_checks"])}
sets of feature verdicts across omitted schedules and arms.</p>
{capacity_section(root)}{synthetic_section(root)}
<p>Each forecast arm used the same three starts, a cap of
{plan["budget_per_start"]:,} residual evaluations per start, and the previous linear
insulin objective. We froze the equations and allowed edits before this comparison.
These schedules have been studied across earlier iterations.</p>
<p><a href="plan.json">Plan</a> · <a href="choices.json">Frozen fold choices</a> ·
<a href="summary.json">Forecasts, scores and acceptance criteria</a></p>
</main></body></html>"""
    output.write_text(html)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.DEFAULT)
    print(render(parser.parse_args().root))
