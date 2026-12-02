"""Report paired glucose and insulin peaks in the compact delay experiment."""

from __future__ import annotations

import argparse
import os
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.t2_meal_revision_fits import INFUSION, MEAL

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-paired-peak-delays-v1"
LABELS = {
    "archived_parent": "Archived four-state parent",
    "control": "Refitted four-state parent",
    "appearance_control": "Shared meal appearance",
    "absorption": "Absorption delay",
    "secretion": "Secretion delay",
}
RIVALS = ("absorption", "secretion")
CONTINUATIONS = {
    "continued": "Original objective",
    "peak_order": "Peak-order objective",
}
PLOT_ARMS = ("appearance_control", *RIVALS)
COLORS = ("#171b23", "#8a8a8a", "#007076", "#bc552c")


def number(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def meal_groups(curves: dict) -> dict[str, list[str]]:
    """Group whole meal schedules by inputs, independently of forecast performance."""
    groups = {"Single": [], "Split": [], "Meal with infusion": []}
    for i, c in sorted(curves.items()):
        active = np.asarray(c["inputs"][MEAL]) > 0
        meals = np.count_nonzero(active & ~np.r_[False, active[:-1]])
        if not meals:
            continue
        if np.any(c["inputs"][INFUSION]):
            group = "Meal with infusion"
        else:
            group = "Split" if meals > 1 else "Single"
        groups[group].append(i)
    return groups


def profiles(root: Path, curves: dict, groups: dict) -> None:
    """Plot the first single- and split-meal events by ID on the same axes."""
    ids = [
        (name, values[0])
        for name, values in groups.items()
        if values and name in {"Single", "Split"}
    ]
    if not ids:
        raise ValueError("No meal-only forecasts to display")
    fig = Figure(figsize=(5.4 * len(ids), 6.4), constrained_layout=True)
    axes = fig.subplots(2, len(ids), squeeze=False, sharex="col", sharey="row")
    for j, (label, i) in enumerate(ids):
        c = curves[i]
        for k, (target, axis_label) in enumerate(
            (("Gp", "Plasma glucose (mg/kg)"), ("I", "Insulin (pmol/L)"))
        ):
            ax = axes[k, j]
            for a, color, style in zip(
                ("observed", *PLOT_ARMS), COLORS, ("-", ":", "--", "-."), strict=True
            ):
                y = (
                    c["observed"][target]
                    if a == "observed"
                    else c["predictions"][a][target]
                )
                ax.plot(c["time"], y, color=color, linestyle=style, linewidth=1.7)
            for start, end in meal_intervals(c["time"], c["inputs"][MEAL]):
                ax.axvspan(start, end, color="#d6dcc4", alpha=0.5, lw=0)
            ax.grid(axis="y", alpha=0.2)
            if j == 0:
                ax.set_ylabel(axis_label)
            if k == 0:
                ax.set_title(f"{label} meal · {i}", loc="left")
            else:
                ax.set_xlabel("Minutes")
    fig.legend(
        [
            Line2D([], [], color=c, linestyle=s)
            for c, s in zip(COLORS, ("-", ":", "--", "-."), strict=True)
        ],
        ["Observed", *[LABELS[a] for a in PLOT_ARMS]],
        loc="outside upper center",
        ncols=2,
        frameon=False,
    )
    fig.savefig(root / "paired-peak-profiles.png", dpi=145)


def outcome_table(models: dict, group: str) -> str:
    rows = []
    for arm, label in LABELS.items():
        if group not in models[arm]:
            continue
        v = models[arm][group]
        p, n = v["paired_peaks"], v["meal_events"]
        denom = p["applicable"]
        rows.append(
            [
                label,
                number(v["nmse"], 5),
                number(v["target_nmse"]["I"], 5),
                number(p["glucose_mae_min"]),
                number(p["insulin_mae_min"]),
                number(p["lag_mae_min"]),
                f"{p['predicted_pairs']}/{denom}",
                f"{p['lag_within_10']}/{denom}",
                f"{p['all_within_10']}/{denom}",
                f"{len(v['complete_with_peaks'])}/{n}",
                f"{p['all_checks_and_timing']}/{denom}",
            ]
        )
    return _table(
        [
            "Model",
            "Three-target NMSE",
            "Insulin NMSE",
            "Glucose peak MAE (min)",
            "Insulin peak MAE (min)",
            "Lag MAE (min)",
            "Both peaks present",
            "Lag within 10 min",
            "Both times and lag within 10 min",
            "Insulin checklist",
            "Checklist and timing",
        ],
        rows,
    )


def order_tables(groups: dict, curves: dict) -> tuple[str, str]:
    """Count success by pulse type and show the observed and predicted signed lag."""
    counts, details = [], []
    for kind, ids in groups.items():
        if not ids:
            continue
        matches = dict.fromkeys(LABELS, 0)
        n = 0
        for i in ids:
            c = curves[i]
            pairs = {a: c["metrics"][a]["paired_peaks"] for a in LABELS}
            obs = pairs["control"]["observed"]
            truth = obs["lag_min"]
            n += int(truth is not None)
            lag = {arm: p["forecast"]["lag_min"] for arm, p in pairs.items()}
            for arm, val in lag.items():
                matches[arm] += int(
                    truth is not None
                    and val is not None
                    and np.sign(truth) == np.sign(val)
                )
            details.append(
                [
                    i,
                    kind,
                    number(obs["Gp"]["time_min"], 0),
                    number(obs["I"]["time_min"], 0),
                    number(truth, 0),
                    *[number(lag[a], 0) for a in LABELS],
                ]
            )
        counts.append([kind, *[f"{v}/{n}" for v in matches.values()]])
    return (
        _table(["Schedule", *LABELS.values()], counts),
        _table(
            [
                "Event",
                "Schedule",
                "Observed Gp peak",
                "Observed I peak",
                "Observed lag",
                *LABELS.values(),
            ],
            details,
        ),
    )


def continuation_figure(path: Path, event: str, curves: dict) -> None:
    """Compare two equal-budget fitted objectives on the same split-meal schedule."""
    original = curves["continued"]
    time = original["time"]
    fig = Figure(figsize=(11, 6.2), constrained_layout=True)
    axes = fig.subplots(2, 2, sharex="col", sharey="row")
    for j, arm in enumerate(RIVALS):
        for k, (target, unit) in enumerate(
            (("Gp", "Plasma glucose (mg/kg)"), ("I", "Insulin (pmol/L)"))
        ):
            ax = axes[k, j]
            ax.plot(time, original["observed"][target], color=COLORS[0], lw=2)
            for (policy, _), color, style in zip(
                CONTINUATIONS.items(), COLORS[2:], ("--", "-."), strict=True
            ):
                ax.plot(
                    time,
                    curves[policy]["predictions"][arm][target],
                    color=color,
                    ls=style,
                    lw=1.7,
                )
            if target == "I":
                times = original["metrics"][arm]["prominent_peaks"]["observed"]
                values = np.interp(times, time, original["observed"][target])
                ax.scatter(times, values, color=COLORS[0], s=14)
            for start, end in meal_intervals(time, original["inputs"][MEAL]):
                ax.axvspan(start, end, color="#d6dcc4", alpha=0.5, lw=0)
            ax.grid(axis="y", alpha=0.2)
            if j == 0:
                ax.set_ylabel(unit)
            if k == 0:
                ax.set_title(f"{LABELS[arm]} · {event}", loc="left")
            else:
                ax.set_xlabel("Minutes")
    fig.legend(
        [
            Line2D([], [], color=c, ls=s)
            for c, s in zip((COLORS[0], *COLORS[2:]), ("-", "--", "-."), strict=True)
        ],
        ["Observed", *CONTINUATIONS.values()],
        loc="outside upper center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(path, dpi=145)


def continuation_section(
    root: Path, continuation: Path, primary: dict, groups: dict, original: dict
) -> list[str]:
    """Show exploratory continued fits against an equally funded control objective."""
    s = sealed_read(continuation / "summary.json")
    if s["omitted"]["primary"] != primary["omitted"]:
        raise ValueError("Continuation has a different primary comparison")
    examples = [
        i
        for i in groups["Split"]
        if len(original[i]["metrics"]["control"]["prominent_peaks"]["observed"]) == 2
    ]
    if not examples:
        raise ValueError("Expected a split meal with two observed peaks")
    curves = {}
    figures = []
    for i in examples:
        curves[i] = {}
        for policy in CONTINUATIONS:
            rec = sealed_read(continuation / "curves" / policy / f"{i}.json")
            curve = rec["value"]
            if (
                curve["observed"] != original[i]["observed"]
                or curve["time"] != original[i]["time"]
            ):
                raise ValueError("Continuation example uses a different schedule")
            curves[i][policy] = curve
        filename = (
            "split-peak-continuation.png"
            if i == examples[0]
            else f"split-peak-continuation-{i}.png"
        )
        continuation_figure(root / filename, i, curves[i])
        figures.append(
            f'<img src="{filename}" alt="Glucose and insulin '
            f'under the two fitting objectives on {escape(i)}">'
        )
    rows, contrasts = [], []
    for arm in ("control", "appearance_control", *RIVALS):
        for p, title in CONTINUATIONS.items():
            g = s["omitted"][p][arm]["meal_only"]
            n, paired = g["meal_events"], g["paired_peaks"]
            c = s["split_peak_contrasts"][p][arm]
            rows.append(
                [
                    LABELS[arm],
                    title,
                    number(g["nmse"], 5),
                    number(paired["lag_mae_min"]),
                    f"{paired['all_within_10']}/{paired['applicable']}",
                    f"{len(g['complete_with_peaks'])}/{n}",
                    f"{paired['all_checks_and_timing']}/{paired['applicable']}",
                    f"{sum(v['same_order'] for v in c.values())}/{len(c)}",
                ]
            )
            if arm in RIVALS:
                for i, v in sorted(c.items()):
                    peaks = curves[i][p]["metrics"][arm]["prominent_peaks"]
                    contrasts.append(
                        [
                            i,
                            LABELS[arm],
                            title,
                            number(v["observed"]),
                            number(v["forecast"]),
                            ", ".join(f"{x:g}" for x in peaks["observed"]),
                            ", ".join(f"{x:g}" for x in peaks["forecast"]) or "None",
                        ]
                    )
    link = escape(os.path.relpath(continuation / "summary.json", root), quote=True)
    return [
        "<h2>Exploratory follow-up on competing peak heights</h2>",
        "<p>The same fitted equations were continued from their saved parameters. "
        "One fit retained the original objective and the other added peak-order "
        "evidence from its fitting events. The two continuations used the same "
        "additional budget. The primary results motivated this exploratory "
        "comparison on the same training rotations.</p>",
        _table(
            [
                "Model",
                "Continuation",
                "Three-target NMSE",
                "Lag MAE (min)",
                "Both times and lag within 10 min",
                "Insulin checklist",
                "Checklist and timing",
                "Ordering at observed split peaks",
            ],
            rows,
        ),
        "<h3>Insulin at the first observed peak minus insulin at the second "
        "(pmol/L)</h3><p>Each forecast is evaluated at the two observed peak "
        "times. A forecast can reproduce their ordering even if its curve "
        "contains only one local maximum.</p>",
        _table(
            [
                "Event",
                "Model",
                "Continuation",
                "Observed difference",
                "Forecast difference",
                "Observed peaks (min)",
                "Forecast peaks (min)",
            ],
            contrasts,
        ),
        *figures,
        "<p>Plots show every split meal with two prominent observed insulin "
        "peaks, in event ID order. Dots mark those two measurements.</p>",
        f'<p><a href="{link}">Continuation scores and fold decisions</a></p>',
    ]


def render(root: Path, continuation: Path | None = None) -> Path:
    """Verify saved evidence and write a self-contained training-only comparison."""
    result = sealed_read(root / "summary.json")
    curves = {}
    for path in sorted((root / "curves" / "omitted").glob("*.json")):
        receipt = sealed_read(path)
        c = receipt["value"]
        if (
            receipt["inputs"]["choices"] != result["choices"]
            or receipt["inputs"]["event"] != path.stem
            or not path.stem.startswith("train_")
            or path.stem not in result["decisions"][c["fold"]]["assessment_ids"]
        ):
            raise ValueError("Unexpected curve identity")
        curves[path.stem] = c
    if not curves or set(curves) != set(
        result["omitted"]["control"]["all"]["event_nmse"]
    ):
        raise ValueError("Omitted forecast roster differs from the summary")
    groups = meal_groups(curves)
    profiles(root, curves, groups)
    counts, detail = order_tables(groups, curves)
    split_peaks = []
    for event in groups["Split"]:
        scores = curves[event]["metrics"]
        lists = [
            scores["control"]["prominent_peaks"]["observed"],
            *[scores[arm]["prominent_peaks"]["forecast"] for arm in RIVALS],
        ]
        split_peaks.append(
            [event, *[", ".join(f"{x:g}" for x in t) or "None" for t in lists]]
        )
    roles = []
    eligibility = []
    for fold, d in sorted(result["decisions"].items()):
        if fold == "full":
            continue
        for arm in RIVALS:
            e = d["eligibility"][arm]
            eligibility.append(
                [
                    fold,
                    LABELS[arm],
                    "Yes" if e["timing_only"] else "No",
                    "Yes" if e["insulin_checklist"] else "No",
                    ", ".join(e["guard_failures"]) or "None",
                    "Yes" if e["all_criteria"] else "No",
                ]
            )
        for role in ("fit", "selection"):
            for arm in RIVALS:
                g = d[role][arm]["meal_only"]
                p = g["paired_peaks"]
                roles.append(
                    [
                        fold,
                        role,
                        LABELS[arm],
                        number(g["nmse"], 5),
                        number(p["lag_mae_min"]),
                        f"{p['all_within_10']}/{p['applicable']}",
                        f"{len(g['complete_with_peaks'])}/{g['meal_events']}",
                    ]
                )
    sections = [
        "<h1>Glucose and insulin peak timing</h1>",
        "<p>Four rotations used eight public training schedules for fitting, four "
        "for selection and four for omitted forecasts. Each of the 16 schedules "
        "was omitted once. Official validation and test data stayed closed.</p>",
        "<p>Both hypotheses add one state to a four-state model in which meal "
        "appearance M drives glucose and insulin. The absorption model passes M "
        "through a delay before it reaches either target. The secretion model "
        "delays the insulin response to M and glucose. The administered-insulin "
        "input stays on its original route in both models.</p>",
        "<h2>Omitted meal-only schedules</h2>",
        outcome_table(result["omitted"], "meal_only"),
        "<p>Lag is insulin peak time minus plasma-glucose peak time. A pair "
        "requires a unique interior maximum for both signals after first meal "
        "onset. A boundary or a tie leaves that peak time unresolved. Missing "
        "predicted pairs count as timing failures. MAEs use measurable forecasts. "
        "The insulin checklist also covers rise, endpoint, final-hour change and "
        "prominent peaks.</p>",
        "<h2>Does each model predict which quantity peaks first?</h2>",
        counts,
        "<p>A zero lag means coincident dominant peaks. On a split meal the "
        "dominant glucose and insulin peaks can follow different pulses. Their "
        "difference measures the order of the two whole-schedule maxima.</p>",
        '<img src="paired-peak-profiles.png" alt="Observed and forecast glucose '
        'and insulin on the first single and split meal by event ID">',
        "<p>The examples are the first omitted single and split meals by event "
        "ID. Shading indicates meal delivery.</p>",
        "<h2>Peak times and signed lag by event (minutes)</h2>",
        detail,
        "<h2>Prominent insulin peaks across split meals</h2>",
        "<p>Times are measured in minutes from trajectory start. A secondary "
        "peak must have a prominence of at least 10 pmol/L.</p>",
        _table(["Event", "Observed", *[LABELS[a] for a in RIVALS]], split_peaks),
        "<h2>Meal with administered insulin</h2>",
        outcome_table(result["omitted"], "infusion"),
        "<h2>Which hypotheses qualified before omitted scoring?</h2>",
        _table(
            [
                "Fold",
                "Model",
                "All timing checks",
                "Full insulin checklist",
                "Targets exceeding forecast-error guard",
                "Retained",
            ],
            eligibility,
        ),
        "<h2>Fitting and selection meals in each rotation</h2>",
        _table(
            [
                "Fold",
                "Role",
                "Model",
                "Three-target NMSE",
                "Lag MAE (min)",
                "Both times and lag within 10 min",
                "Insulin checklist",
            ],
            roles,
        ),
        '<p><a href="summary.json">Complete event-group scores and decisions</a></p>',
    ]
    if continuation is not None:
        sections.extend(
            continuation_section(root, continuation, result, groups, curves)
        )
    css = (
        "body{font:16px/1.5 system-ui;max-width:1150px;margin:32px auto;"
        "padding:0 12px;color:#1c2933}.scroll{overflow:auto}"
        "th,td{padding:.35em .55em;text-align:right;border-bottom:1px solid #ccc}"
        "th:first-child,td:first-child{text-align:left}table{border-collapse:collapse}"
        "img{max-width:100%;height:auto}"
    )
    target = root / "REPORT.html"
    target.write_text(
        '<!doctype html><meta charset="utf-8"><title>Paired peak timing</title><style>'
        + css
        + "</style>"
        + "\n".join(sections)
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--continuation", type=Path)
    args = parser.parse_args()
    print(render(args.root, args.continuation))


if __name__ == "__main__":
    main()
