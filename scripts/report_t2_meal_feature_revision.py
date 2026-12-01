"""Replay the paired forecasts and identify the insulin features each meal missed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import refit_t2_selected_meal_models as original
from scripts import run_t2_compact_meal as scoring
from scripts.report_t2_meal_history_revision import (
    INFUSION,
    MEAL,
    _table,
    meal_intervals,
)
from scripts.t2_meal_revision_fits import load_rows

DEFAULT = original.DEFAULT.parent / "t2-meal-feature-revision-20261201"
ARMS = ("baseline", "revised")
LABELS = {
    "timing": "Dominant peak time",
    "rise": "Peak rise",
    "peaks": "Prominent peak list",
    "endpoint": "Final level",
    "late_change": "Final-hour change",
}


def failures(event: dict) -> set[str]:
    """Count split/single prominent-peak failures once, independently of dominance."""
    if not event["meal_count"]:
        return set()
    checks = event["checks"]
    return {k for k in LABELS if k in checks and not checks[k]} | (
        set() if event["all_prominent_peaks"] else {"peaks"}
    )


def describe(events: dict, ids: list[str]) -> dict:
    """Aggregate overlapping reasons and identify the events for each reason."""
    if (
        not ids
        or not all(events[i]["meal_count"] for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected distinct meal schedules")
    missed = {i: failures(events[i]) for i in ids}
    late = {"endpoint", "late_change"}
    return {
        "passed": [i for i, s in missed.items() if not s],
        "failed": [i for i, s in missed.items() if s],
        "misses": {k: [i for i, s in missed.items() if k in s] for k in LABELS},
        "any_late": [i for i, s in missed.items() if s & late],
        "only_late": [i for i, s in missed.items() if s and s <= late],
    }


def audit(source: Path, prior_source: Path, rows: dict):
    """Reproduce the saved metrics and check each fold against the prior experiment."""
    summary = sealed_read(source / "summary.json")
    old = sealed_read(prior_source / "summary.json")
    plan = sealed_read(prior_source / "plan.json")
    if (
        plan["artifact_sha256"] != old["plan"]
        or plan["training"] != content_sha256(rows)
        or set(old["curves"]) != set(summary["curves"])
        or set(rows) != set(old["curves"])
    ):
        raise ValueError("Expected the same registered training cohort and comparator")
    folds = {
        i: fold
        for fold, panel in plan["panels"].items()
        for i in panel["assessment_ids"]
    }
    if len(folds) != len(rows):
        raise ValueError("The omitted-event populations differ")
    curves, scores = {}, {a: {} for a in ARMS}
    for i in sorted(rows):
        old_curve = sealed_read(prior_source / "curves" / f"{i}.json")
        c = sealed_read(source / "curves" / f"{i}.json")
        fold = folds[i]
        r = rows[i]
        if (
            old_curve["artifact_sha256"] != old["curves"][i]
            or c["artifact_sha256"] != summary["curves"][i]
            or c["event"] != i
            or c["fold"] != fold
            or c["observed"] != r["targets"]
            or c["time"] != r["time"]
            or old_curve["value"]["family12"] != c["predictions"]["baseline"]
        ):
            raise ValueError(f"Changed reference or schedule for {i}")
        curves[i] = c
        for a in ARMS:
            m = scoring.measure(
                r, c["predictions"][a], old["panels"][fold]["variances"]
            )
            if m != summary["events"][a][i]:
                raise ValueError(f"Cannot reproduce {a} scores for {i}")
            scores[a][i] = m
    return summary, curves, scores


def _times(times: list) -> str:
    return ", ".join(f"{t:.0f}" for t in times) or "—"


def _fail_string(event: dict) -> str:
    missed = failures(event)
    return ", ".join(label for k, label in LABELS.items() if k in missed) or "Pass"


def _schedule(row: dict) -> str:
    intervals = meal_intervals(row["time"], row["inputs"][MEAL])
    grams = np.trapezoid(row["inputs"][MEAL], row["time"])
    times = _times([s for s, _ in intervals])
    suffix = " total" if len(intervals) > 1 else ""
    return f"{grams:g} g{suffix} at {times} min"


def profiles(root: Path, ids: list, rows: dict, curves: dict) -> None:
    """Plot the ten independent paired forecasts, with the recovery window shaded."""
    colors = ("#141a23", "#cc643a", "#007f75")
    fig = Figure(figsize=(13, 2.52 * ((len(ids) + 2) // 3)), layout="constrained")
    axes = fig.subplots((len(ids) + 2) // 3, 3, squeeze=False)
    for ax, i in zip(axes.flat, ids, strict=False):
        row, c = rows[i], curves[i]
        t = np.asarray(row["time"])
        for trace, color, style in zip(
            [row["targets"]["I"], *[c["predictions"][a]["I"] for a in ARMS]],
            colors,
            ("-", "--", "-."),
            strict=True,
        ):
            ax.plot(t, trace, color=color, lw=1.7, ls=style)
        ax.axvspan(t[-1] - 60, t[-1], color="#dbe8ef", alpha=0.5, lw=0)
        ax.set_title(f"{i} · {_schedule(row)}", fontsize=10, loc="left")
        ax.grid(axis="y", alpha=0.18)
        ax.set_xlim(t[0], t[-1])
    for ax in list(axes.flat)[len(ids) :]:
        ax.set_visible(False)
    fig.supxlabel("Time (min)")
    fig.supylabel("Insulin (pmol/L)")
    fig.legend(
        [
            Line2D([], [], color=c, ls=s)
            for c, s in zip(colors, ("-", "--", "-."), strict=True)
        ],
        ["Observed", "Previous family refit", "Fold-selected revision"],
        loc="outside upper center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(root / "paired-meal-profiles.png", dpi=145)


def refit_control(
    root: Path, scores: dict, curves: dict, rows: dict, old: dict
) -> dict:
    """Verify that the reweighting control compares the same baseline on every event."""
    result = sealed_read(root / "summary.json")
    scores["reweighted"] = {}
    for i, r in sorted(rows.items()):
        c = sealed_read(root / "curves" / f"{i}.json")
        if c["artifact_sha256"] != result["curves"][i]:
            raise ValueError(f"Unexpected reweighting curve for {i}")
        forecasts = c["value"]
        if forecasts["baseline"] != curves[i]["predictions"]["baseline"]:
            raise ValueError(f"Reweighting control has a different baseline for {i}")
        var = old["panels"][curves[i]["fold"]]["variances"]
        m = scoring.measure(r, forecasts["reweighted"], var)
        if m != result["events"]["reweighted"][i]:
            raise ValueError(f"Reweighting control scores differ for {i}")
        scores["reweighted"][i] = m
    return result


def policies(ids: list, events: dict, rows: dict) -> str:
    """Compare the two predefined policies without picking one on outer outcomes."""
    table = []
    for name, label in (
        ("baseline", "Previous family refit"),
        ("revised", "Equation revision"),
        ("reweighted", "Coefficient reweighting"),
    ):
        e = events[name]
        groups = (
            e,
            {i: e[i] for i in ids},
            {i: v for i, v in e.items() if np.any(rows[i]["inputs"][INFUSION])},
        )
        m = [scoring.aggregate(g) for g in groups]
        table.append(
            [
                label,
                f"{len(m[1]['complete_with_peaks'])}/{len(ids)}",
                *[f"{v['nmse']:.5f}" for v in m],
                f"{m[1]['peak_time_mae_min']:.1f}",
                f"{m[1]['rise_mae']:.1f}",
            ]
        )
    return _table(
        [
            "Policy",
            "Complete meal-only profiles",
            "All 16 NMSE",
            "Meal-only NMSE",
            "Infusion NMSE",
            "Timing MAE (min)",
            "Rise MAE (pmol/L)",
        ],
        table,
    )


def development(rows: dict, old: dict, summary: dict, control: dict) -> str:
    """Recover diagnostics available before the 12-event refit in each rotation."""
    root = original.capacity.DEFAULT
    plan, locked = (sealed_read(root / n) for n in ("plan.json", "choices.json"))
    table, selection = [], []
    for fold, panel in original.prior.panels(set(rows)).items():
        _, model, digest = original.old_selection(fold, root, locked, plan)
        if digest != old["panels"][fold]["old"]:
            raise ValueError("Previous family changed")
        var = old["panels"][fold]["variances"]
        choice = summary["folds"][fold]
        picked = choice["selected"]
        old_score, new_score = (
            choice["scores"][n]["selection"] for n in ("baseline", picked)
        )
        selection.append(
            [
                fold,
                picked,
                control["folds"][fold]["selected"],
                f"{old_score['complete']} → {new_score['complete']}",
                f"{old_score['failed_checks']} → {new_score['failed_checks']}",
                f"{old_score['meal_nmse']:.5f} → {new_score['meal_nmse']:.5f}",
            ]
        )
        for role in ("fit", "selection"):
            scores = {}
            for i in panel[role + "_ids"]:
                r = rows[i]
                if np.any(r["inputs"][INFUSION]) or not np.any(r["inputs"][MEAL]):
                    continue
                p = original.local.predict(model, original.prior.seq.forecast_inputs(r))
                scores[i] = scoring.measure(r, p, var)
            d = describe(scores, list(scores))
            table.append(
                [
                    fold,
                    role,
                    len(scores),
                    len(d["passed"]),
                    *[len(d["misses"][k]) for k in LABELS],
                ]
            )
    return (
        _table(
            [
                "Fold",
                "Role",
                "Meal-only events",
                "Complete",
                *[f"Missed {v.lower()}" for v in LABELS.values()],
            ],
            table,
        )
        + "<h3>Which revision was selected in each fold?</h3>"
        + _table(
            [
                "Fold",
                "Equation choice",
                "Weight choice",
                "Complete selection meals",
                "Failed selection checks",
                "Selection meal-only NMSE",
            ],
            selection,
        )
    )


def feature_details(ids: list, scores: dict, arm: str) -> str:
    """Show observed and predicted traits directly, with errors in physical units."""
    rows = []
    for i in ids:
        e = scores[arm][i]
        paired = [
            f"{e['observed'][k]:.1f} → {e['predicted'][k]:.1f}"
            for k in ("peak_time_min", "rise", "end_level", "late_change")
        ]
        peaks = e["prominent_peaks"]
        rows.append(
            [
                i,
                *paired,
                f"{_times(peaks['observed'])} → {_times(peaks['forecast'])}",
                _fail_string(e),
            ]
        )
    return _table(
        [
            "Schedule",
            "Dominant peak after meal (min)",
            "Rise (pmol/L)",
            "Final level (pmol/L)",
            "Final-hour change (pmol/L)",
            "Prominent peaks on clock (min)",
            "Missed features",
        ],
        rows,
    )


def report(
    root: Path,
    prior_source: Path = original.DEFAULT,
    control_root: Path = DEFAULT.parent / "t2-meal-feature-fit-20261201",
) -> Path:
    rows = load_rows()
    summary, curves, scores = audit(root, prior_source, rows)
    ids = [
        i
        for i in sorted(rows)
        if scores["baseline"][i]["meal_count"]
        and not np.any(rows[i]["inputs"][INFUSION])
    ]
    old = sealed_read(prior_source / "summary.json")
    control = refit_control(control_root, scores, curves, rows, old)
    development_table = development(rows, old, summary, control)
    policy_table = policies(ids, scores, rows)
    metrics = {a: describe(scores[a], ids) for a in ARMS}
    before, after = (metrics[a] for a in ARMS)
    regained = sorted(set(after["passed"]) - set(before["passed"]))
    lost = sorted(set(before["passed"]) - set(after["passed"]))
    checks_table = _table(
        [
            "Criterion",
            "Previous misses",
            "Revised misses",
            "Previous schedules missing the criterion",
        ],
        [
            [
                label,
                len(before["misses"][k]),
                len(after["misses"][k]),
                ", ".join(before["misses"][k]) or "—",
            ]
            for k, label in LABELS.items()
        ],
    )
    per_event = _table(
        [
            "Schedule",
            "Meal input",
            "Fold",
            "Previous missed features",
            "Revised missed features",
            "Previous NMSE",
            "Revised NMSE",
        ],
        [
            [
                i,
                _schedule(rows[i]),
                curves[i]["fold"],
                *[_fail_string(scores[a][i]) for a in ARMS],
                *[f"{scores[a][i]['nmse']:.5f}" for a in ARMS],
            ]
            for i in ids
        ],
    )
    sealed_write(
        root / "report-audit.json",
        {
            "baseline_summary": old["artifact_sha256"],
            "revision_summary": summary["artifact_sha256"],
            "coefficient_control_summary": control["artifact_sha256"],
            "meal_only": {a: describe(e, ids) for a, e in scores.items()},
            "gained": regained,
            "lost": lost,
        },
    )
    largest_gain = max(
        ids, key=lambda i: scores["baseline"][i]["nmse"] - scores["revised"][i]["nmse"]
    )
    gains = [scores[a][largest_gain]["nmse"] for a in ARMS]
    other = [
        np.mean([scores[a][i]["nmse"] for i in ids if i != largest_gain]) for a in ARMS
    ]
    profiles(root, ids, rows, curves)
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which omitted meal forecasts improved?</title>
<style>
body{{max-width:86rem;margin:2rem auto;padding:0 3%;font:16px/1.5 system-ui;
color:#19383a}} h1,h2{{line-height:1.2}} p{{max-width:88ch}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}
td,th{{text-align:left;padding:.45rem;border-bottom:1px solid #cfdcdb}}
th{{background:#eaf3f1}} .scroll{{overflow-x:auto}} img{{width:100%;height:auto}}
section{{margin:2rem 0}}</style><main>
<h1>Which omitted meal forecasts improved?</h1>
<p>The previous family refit passed <b>{len(before["passed"])}/{len(ids)}</b>
meal-only schedules. The fold-selected revision passed
<b>{len(after["passed"])}/{len(ids)}</b>.
{len(regained)} previously failing schedules passed ({", ".join(regained) or "none"}).
{len(lost)} previous passes were lost ({", ".join(lost) or "none"}).</p>
<p>Each schedule was withheld as a whole in one of four rotations of the 16 public
training events. The primary comparison covers the ten schedules containing meals
and zero insulin infusion. Each NMSE averages glucose, insulin and disposal using
the same original fitting-event variances.</p>
<section><h2>Why meals failed</h2>
<p>Among the {len(before["failed"])} previous failures, {len(before["any_late"])}
missed the final level, the final-hour change, or both.
For {len(before["only_late"])} of them, late recovery alone accounted for the failure.
A schedule can appear in several rows.</p>{checks_table}
<p>For train_009 the old forecast put both peaks within two minutes of the observed
times, yet the second predicted peak was tallest. This shifted the dominant peak
by 44 minutes. On train_004 the previous fit reproduced the dominant peak, rise and
recovery but added a prominent peak at minute 39. On train_005 it missed the early
peak at minute 41, underestimated the rise by 98.2 pmol/L and ended 50.7 pmol/L too
high.</p></section>
<section><h2>Evidence available inside each fold</h2>
<p>Counts below use the previous eight-event fit on its own fitting meals and its
selection meals. The two choices were made before refitting on the combined 12
training events. The omitted schedules appear only in the forecast comparison.</p>
{development_table}
<p>Recovery candidates add filtered terms with 35- and 90-minute time constants.
Joint candidates also include 5- and 20-minute terms for rapid changes. These
terms use ingested meal history, simulated plasma glucose and supplied tissue
glucose and glucose production. “Fitted” keeps the existing insulin response
as the reference. “Parent” starts the insulin correction from the underlying
parent equation. “Regular” and “weak” label the two ridge penalties.</p></section>
<section><h2>Three policies on identical schedules</h2>{policy_table}
<p>The equation revision and coefficient-only revision are separate policies. Their
choices are evaluated on the same omitted events. The largest decrease in mean squared
error occurred on {largest_gain} ({_schedule(rows[largest_gain])}). Its NMSE changed
from {gains[0]:.5f} to {gains[1]:.5f}. On the nine other meal schedules the mean
changed from {other[0]:.5f} to {other[1]:.5f}. Both newly passing meals belonged
to a single fold. Previous work also used these folds
for method development. Official validation and test remain unopened.</p></section>
<section><h2>Paired forecasts</h2>{per_event}
<img src="paired-meal-profiles.png"
alt="Observed insulin and both forecasts for each omitted meal schedule">
<p>The shading covers the final 60 minutes. Each plot has its own concentration
scale.</p></section>
<section><h2>Measured and predicted insulin features</h2>
<p>Each cell gives observed → forecast. The dominant peak must be within 10 minutes
and its rise within the larger of 5 pmol/L and 10% of the measured rise from meal
onset. Final level and final-hour change each allow 5 pmol/L absolute error. Change
means final insulin minus insulin 60 minutes earlier. Every local maximum with
prominence of at least 10 pmol/L must match in count and time, within 10 minutes.</p>
<h3>Previous refit</h3>{feature_details(ids, scores, "baseline")}
<h3>Fold-selected revision</h3>{feature_details(ids, scores, "revised")}</section>
<section><h2>What the 174 coefficients describe</h2>
<p>The earlier model fitted all 16 training schedules. Its positive insulin and disposal
model shares 87 smooth basis functions describing meal exposure and glucose signals.
Each function has one insulin weight and one disposal weight shared across schedules.
The 174 coefficients count those weights. The underlying equations, eight coordinates
per center and input scales are additional model information. “Calibrated” means the
existing infusion gain was fitted to the insulin difference on the matched 90 g meals.
The eight omitted failures in this report came from the fold-specific 12-event
refits.</p>
<p><a href="../t2-meal-incumbent-pruning-20261201/gain-fit/calibrated-model.json">
Calibrated 174-weight model</a></p></section>
<p><a href="summary.json">Sealed equation revision results</a>
 · <a href="../t2-meal-feature-fit-20261201/summary.json">Coefficient-only control</a>
</p></main></html>"""
    dest = root / "REPORT.html"
    dest.write_text(page)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=DEFAULT)
    cli.add_argument("--prior", type=Path, default=original.DEFAULT)
    cli.add_argument(
        "--control", type=Path, default=DEFAULT.parent / "t2-meal-feature-fit-20261201"
    )
    args = cli.parse_args()
    print(report(args.source, args.prior, args.control))
