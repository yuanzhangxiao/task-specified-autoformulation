"""Audit registered T2 meal-history forecasts using only training-event receipts."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import t2_meal_shape_audit as shape
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.t2_meal_revision_fits import INFUSION, MEAL

DEFAULT = (
    Path(__file__).resolve().parents[1] / "output/t2-meal-history-revision-20261130"
)
ROLES = ("assessment", "full")
ARM_NAMES = {"parent": "Reference", "selected": "Selected"}
ROLE_NAMES = {
    "assessment": "Held-out training schedules",
    "full": "All-training replay",
}
IDS = [f"train_{i:03d}" for i in range(16)]
COLORS = {"observed": "#151b20", "parent": "#888480", "selected": "#007797"}


def _number(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def load_curves(root: Path, summary: dict, role: str) -> dict:
    """Check complete forecast identities against the sealed training-only summary."""
    if role not in ROLES:
        raise ValueError("Unknown training assessment role")
    digests = summary["curves"][role]
    if set(digests) != set(IDS):
        raise ValueError("Require the complete registered training cohort")
    curves = {}
    for key, digest in sorted(digests.items()):
        row = sealed_read(root / "curves" / role / f"{key}.json")
        if (row["event"], row["role"], row["artifact_sha256"]) != (key, role, digest):
            raise ValueError(
                f"Forecast {key} differs from the registered {role} receipt"
            )
        curves[key] = row
    return curves


def audit_role(curves: dict) -> dict:
    """Score both arms from the same observed trajectories and fitting variances."""
    arm_events, by_arm = {}, {}
    for arm in shape.ARMS:
        events = {}
        for key, row in curves.items():
            events[key] = shape.shape_event(
                row["time"],
                row["inputs"][MEAL],
                row["observed"],
                row["predictions"][arm],
                row["variances"],
            )
        arm_events[arm], by_arm[arm] = events, shape.shape_summary(events)
    control_ids = [
        i
        for i, c in curves.items()
        if not np.any(c["inputs"][MEAL]) and not np.any(c["inputs"][INFUSION])
    ]
    meal_only_ids = [
        i
        for i, c in curves.items()
        if np.any(c["inputs"][MEAL]) and not np.any(c["inputs"][INFUSION])
    ]
    changes = {
        i: {
            name: float(
                np.max(
                    np.abs(
                        np.subtract(
                            curves[i]["predictions"]["parent"][name],
                            curves[i]["predictions"]["selected"][name],
                        )
                    )
                )
            )
            for name in shape.TARGETS
        }
        for i in control_ids
    }
    return {
        "summary": by_arm,
        "events": arm_events,
        "meal_only": {
            arm: shape.shape_summary({i: events[i] for i in meal_only_ids})
            for arm, events in arm_events.items()
        },
        "untreated_max_parent_child_difference": changes,
        "infusion_contrast": shape.infusion_contrast(
            curves["train_003"], curves["train_015"], MEAL, INFUSION
        ),
    }


def _plot(
    curves: dict, path: Path, target: str, keys: list[str], child_label="Selected"
) -> None:
    """Show observed, reference and selected forecasts for aligned whole events."""
    columns = 4
    fig = Figure(
        figsize=(13, 2.65 * ((len(keys) + 3) // 4) + 0.5), layout="constrained"
    )
    axes = fig.subplots((len(keys) + 3) // 4, columns, squeeze=False)
    for ax, key in zip(axes.flat, keys, strict=True):
        curve = curves[key]
        t = curve["time"]
        ax.plot(
            t,
            curve["observed"][target],
            color=COLORS["observed"],
            lw=2,
            label="Observed",
        )
        for arm, style in (("parent", "--"), ("selected", "-.")):
            ax.plot(
                t,
                curve["predictions"][arm][target],
                style,
                lw=1.6,
                color=COLORS[arm],
                label=ARM_NAMES[arm] if arm == "parent" else child_label,
            )
        for a, b in meal_intervals(t, curve["inputs"][MEAL]):
            ax.axvspan(a, b, color="#e7b33d", alpha=0.24)
        ax.set_title(key, size=11)
        ax.grid(axis="y", alpha=0.21)
        ax.spines[["top", "right"]].set_visible(False)
    units = {
        "I": "Insulin (pmol/L)",
        "Gp": "Plasma glucose mass (mg/kg)",
        "U": "Disposal (mg/kg/min)",
    }
    fig.supylabel(units[target])
    fig.supxlabel("Time (min)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(path, dpi=145)


def _aggregate(summaries: dict) -> str:
    rows = []
    for role, data in summaries.items():
        for arm, v in data["summary"].items():
            rows.append(
                [
                    ROLE_NAMES[role],
                    ARM_NAMES[arm],
                    _number(v["nmse"], 5),
                    *[_number(v["target_nmse"][k], 5) for k in shape.TARGETS],
                    _number(v["peak_time_mae_min"]),
                    _number(v["rise_mae"]),
                    _number(v["peak_level_mae"]),
                    _number(v["late_change_mae"]),
                    _number(v["end_level_mae"]),
                ]
            )
    return _table(
        [
            "Event use",
            "Model",
            "Mean NMSE",
            "Gp NMSE",
            "I NMSE",
            "U NMSE",
            "Peak time MAE (min)",
            "Rise MAE",
            "Peak level MAE",
            "Final-hour change MAE",
            "Final level MAE",
        ],
        rows,
    )


def _matched(summaries: dict) -> str:
    rows = []
    for key, label in shape.CHECKS.items():
        counts = []
        for role in ROLES:
            for arm in shape.ARMS:
                check = summaries[role]["summary"][arm]["checks"][key]
                counts.append(f"{check['matched']}/{check['applicable']}")
        rows.append([label, *counts])
    counts = []
    for role in ROLES:
        for arm in shape.ARMS:
            s = summaries[role]["summary"][arm]
            counts.append(f"{len(s['all_meal_checks_matched'])}/{s['meal_events']}")
    rows.append(["Entire meal checklist", *counts])
    return _table(
        [
            "Reporting check",
            "Held-out reference",
            "Held-out selected",
            "All-training reference",
            "All-training selected",
        ],
        rows,
    )


def _late_targets(summaries: dict) -> str:
    units = {"Gp": "mg/kg", "I": "pmol/L", "U": "mg/kg/min"}
    rows = []
    for role, audit in summaries.items():
        for name, unit in units.items():
            arms = [audit["summary"][k]["late_target_mae"][name] for k in shape.ARMS]
            rows.append(
                [
                    ROLE_NAMES[role],
                    f"{name} ({unit})",
                    _change(*arms, "end_error", 3),
                    _change(*arms, "late_change_error", 3),
                ]
            )
    return _table(
        ["Event use", "Target", "Final level MAE", "Final-hour change MAE"], rows
    )


def _change(before: dict, after: dict, field: str, digits: int = 1) -> str:
    return f"{_number(before.get(field), digits)} → {_number(after.get(field), digits)}"


def _event_table(audit: dict, curves: dict) -> str:
    rows = []
    for key, row in sorted(curves.items()):
        ref = audit["events"]["parent"][key]
        new = audit["events"]["selected"][key]

        start_int = meal_intervals(row["time"], row["inputs"][MEAL])
        schedule = []
        for a, b in start_int:
            t = np.asarray(row["time"])
            ix = (t >= a) & (t <= b)
            dose = np.trapezoid(np.asarray(row["inputs"][MEAL])[ix], t[ix])
            schedule.append(f"{dose:g} g @ {a:g}")
        if np.any(row["inputs"][INFUSION]):
            schedule.append("infusion")
        missed = [shape.CHECKS[k] for k, v in new["checks"].items() if not v]
        rows.append(
            [
                key,
                ", ".join(schedule) or "Untreated",
                str(row["fold"]),
                f"{ref['nmse']:.4f} → {new['nmse']:.4f}",
                _change(ref, new, "insulin_rmse"),
                _change(ref, new, "peak_time_error_min"),
                _change(ref, new, "rise_error"),
                _change(ref, new, "peak_level_error"),
                _change(ref, new, "late_change_error"),
                _change(ref, new, "end_level_error"),
                ", ".join(missed) or ("—" if not schedule else "All met"),
            ]
        )
    return _table(
        [
            "Event",
            "Schedule (min)",
            "Fit",
            "Mean NMSE",
            "Insulin RMSE",
            "Peak time error",
            "Rise error",
            "Peak level error",
            "Final-hour change error",
            "Final level error",
            "Remaining meal checks",
        ],
        rows,
    )


def _split_table(audits: dict) -> str:
    rows = []
    for role in ROLES:
        for key, e in sorted(audits[role]["events"]["parent"].items()):
            if e["meal_count"] < 2:
                continue
            o = e["prominent_peaks"]["observed"]
            p = e["prominent_peaks"]["forecast"]
            n = audits[role]["events"]["selected"][key]["prominent_peaks"]["forecast"]
            rows.append(
                [
                    ROLE_NAMES[role],
                    key,
                    *[", ".join(f"{v:g}" for v in s) or "None" for s in (o, p, n)],
                ]
            )
    return _table(
        [
            "Event use",
            "Split meal",
            "Measured peak minutes",
            "Reference peak minutes",
            "Selected peak minutes",
        ],
        rows,
    )


def _control_table(audits: dict) -> str:
    rows = []
    for role, audit in audits.items():
        diffs = audit["untreated_max_parent_child_difference"]
        d = audit["infusion_contrast"]
        r = audit["events"]["selected"]["train_011"]
        rows.append(
            [
                ROLE_NAMES[role],
                len(diffs),
                _number(max(values["I"] for values in diffs.values()), 5),
                _number(r["insulin_rmse"]),
                f"{d['observed_max_increase']:.2f} @ {d['time_at_max_increase_min']:g}",
                _change(d["parent"], d["selected"], "at_measured_max", 2),
                _change(d["parent"], d["selected"], "rmse_after_onset", 2),
            ]
        )
    return _table(
        [
            "Event use",
            "Untreated events",
            "Largest untreated I change",
            "Train 011 I RMSE",
            "Measured infusion increase @ minute",
            "Forecast increase at same time",
            "Post-onset contrast RMSE",
        ],
        rows,
    )


def _family_scores(summary: dict, role: str) -> str:
    rows = []
    for name, result in summary[role].items():
        m = result["metrics"]
        rows.append(
            [
                name,
                _number(m["nmse"], 5),
                *[_number(m["target_nmse"][k], 5) for k in shape.TARGETS],
                _number(m["peak_time_mae_min"]),
                _number(m["rise_mae"]),
            ]
        )
    return _table(
        [
            "Policy/family",
            "Mean NMSE",
            "Gp NMSE",
            "I NMSE",
            "U NMSE",
            "Peak time MAE (min)",
            "Rise MAE",
        ],
        rows,
    )


def _meal_only(audits: dict) -> str:
    rows = []
    for role, result in audits.items():
        for key, title in (("summary", "All meals"), ("meal_only", "Meals alone")):
            arms = [result[key][a] for a in shape.ARMS]
            rows.append(
                [
                    ROLE_NAMES[role],
                    title,
                    arms[0]["meal_events"],
                    _change(*arms, "peak_time_mae_min", 2),
                    _change(*arms, "rise_mae", 2),
                    _change(*arms, "peak_level_mae", 2),
                    _change(*arms, "end_level_mae", 2),
                ]
            )
    return _table(
        [
            "Event use",
            "Schedules",
            "Meal events",
            "Peak time MAE",
            "Peak rise MAE",
            "Peak level MAE",
            "End level MAE",
        ],
        rows,
    )


def report(root: Path) -> Path:
    """Render training controls, all event diagnostics, and both evaluation roles."""
    s = sealed_read(root / "summary.json")
    curves = {role: load_curves(root, s, role) for role in ROLES}
    audits = {role: audit_role(data) for role, data in curves.items()}
    diagnostic_name = s["folds"]["full"]["shape_only"]
    diagnostic_curves = {
        key: row
        | {
            "predictions": {
                "parent": row["predictions"]["parent"],
                "selected": row["predictions"][diagnostic_name],
            }
        }
        for key, row in curves["full"].items()
    }
    diagnostic = audit_role(diagnostic_curves)
    for role in ROLES:
        for arm in shape.ARMS:
            new = audits[role]["summary"][arm]
            reported = s[role][arm]["metrics"]
            if not np.isclose(new["nmse"], reported["nmse"], rtol=1e-10, atol=1e-12):
                raise ValueError("Recomputed NMSE differs from the registered result")
    sealed_write(
        root / "shape-audit.json",
        {
            "summary_digest": s["artifact_sha256"],
            "tolerances": {
                "minutes": shape.TIMING_MIN,
                "absolute_insulin": shape.ABSOLUTE_INSULIN,
                "rise_fraction": shape.RISE_FRACTION,
                "prominence": shape.PROMINENCE,
            },
            "roles": audits,
            "full_shape_only": {"family": diagnostic_name, "audit": diagnostic},
        },
    )
    for role in ROLES:
        _plot(curves[role], root / f"{role}-insulin.png", "I", IDS)
    _plot(diagnostic_curves, root / "full-shape-insulin.png", "I", IDS, diagnostic_name)
    group = ["train_003", "train_005", "train_009", "train_010"]
    for target in ("Gp", "U"):
        _plot(curves["assessment"], root / f"assessment-{target}.png", target, group)
    fold_rows = [
        [k, ", ".join(v["assessment_ids"]), str(v["selected"])]
        for k, v in s["folds"].items()
        if k != "full"
    ]
    held = audits["assessment"]["summary"]
    full = audits["full"]["summary"]
    hmae, rmae = [held[a]["peak_time_mae_min"] for a in shape.ARMS]
    alls = {role: audits[role]["summary"]["selected"] for role in ROLES}
    conclusions = (
        f"Held-out mean three-target NMSE changed from {held['parent']['nmse']:.5f} "
        f"to {held['selected']['nmse']:.5f}, and meal peak timing MAE from "
        f"{hmae:.2f} to {rmae:.2f} minutes. The selected model met the full "
        f"meal checklist on {len(alls['assessment']['all_meal_checks_matched'])} of "
        f"{alls['assessment']['meal_events']} held-out meal events and "
        f"{len(alls['full']['all_meal_checks_matched'])} of "
        f"{full['selected']['meal_events']} events in the all-training replay."
    )
    scope = (
        "Both comparisons use public training trajectories. In the held-out table, "
        "the fitted reference and revision share the same fold. The all-training "
        "comparison scores the final export on events available during its fitting "
        "and selection. Similar schedules have been studied in earlier development."
    )
    challenger = diagnostic["summary"]["selected"]
    reference = full["parent"]
    diagnostic_text = (
        f"The best all-training score on the combined meal-shape objective came from "
        f"{escape(diagnostic_name)}. Peak timing MAE changed from "
        f"{reference['peak_time_mae_min']:.2f} to {challenger['peak_time_mae_min']:.2f}"
        f" minutes, insulin rise MAE from {reference['rise_mae']:.2f} to "
        f"{challenger['rise_mae']:.2f} pmol/L, and disposal NMSE from "
        f"{reference['target_nmse']['U']:.6f} to {challenger['target_nmse']['U']:.6f}. "
        f"It matched the entire meal checklist on "
        f"{len(challenger['all_meal_checks_matched'])}/"
        f"{challenger['meal_events']} events."
    )
    tables = "".join(
        f"<details><summary>{escape(ROLE_NAMES[r])} per-event "
        f"errors</summary>{_event_table(audits[r], curves[r])}</details>"
        for r in ROLES
    )
    path = root / "REPORT.html"
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>T2 meal-history revision</title><style>body{{font:16px/1.55 system-ui;
color:#1b3036;max-width:82rem;margin:3% auto;padding:0 3%}}
table{{border-collapse:collapse;
font-size:.91rem;width:100%;font-variant-numeric:tabular-nums}}
td,th{{padding:.42em .55em;
border-bottom:1px solid #d8e2e1;text-align:left}}th{{background:#eaf1f0}}
.scroll{{overflow-x:auto}}
p{{max-width:86ch}}h2{{margin-top:2rem}}img{{max-width:100%}}details{{margin:1rem 0}}
summary{{cursor:pointer;font-weight:600}}</style><main>
<h1>Does meal history improve whole-event T2 forecasts?</h1>
<p>{conclusions}</p><p>{scope}</p>
<h2>Trajectory error</h2>{_aggregate(audits)}
<p>Each event contributes equally. Each target's squared error after time zero uses
its fitting-event variance. Insulin levels and level changes are in pmol/L.</p>
<h2>Matched meal characteristics</h2>{_matched(audits)}
<p>These are study diagnostics. The public specification supplies the 10-minute meal
pulse duration, which we use as a timing tolerance. The other reporting tolerances are
5 pmol/L or 10% of the observed insulin rise, whichever is larger, and 5 pmol/L for
both the final level and final-hour change. For split meals, the count of interior
local peaks with prominence of at least 10 pmol/L must match. Each peak must
also occur within 10 minutes of its observed counterpart.</p>
<h2>Split-meal peaks</h2>{_split_table(audits)}
<h2>Late recovery after meals</h2>{_late_targets(audits)}
<p>Reference and selected mean absolute errors use each target's physical units.
The final-hour change measures the direction and magnitude of recovery.</p>
<h2>Untreated and infusion controls</h2>{_control_table(audits)}
<p>The matched 90 g meals in train_003 and train_015 have identical initial targets.
Only train_015 includes administered insulin. The contrast includes subsequent changes
in the supplied auxiliary channels.</p>
<p>The fold assessing train_015 had no insulin infusion during fitting. That fold
could not estimate an infusion gain from a response to administered insulin. The
following sensitivity comparison keeps the model fixed and shows meal-shape error
when the single meal-plus-infusion event is included or excluded.</p>
{_meal_only(audits)}
<h2>Errors for each event</h2><p>Values run from reference to selected. Signed errors
subtract observations from predictions. Peak times are in minutes.</p>{tables}
<h2>Held-out insulin trajectories</h2><img src="assessment-insulin.png"
alt="Observed and forecast insulin on all sixteen held-out training events">
<p>Shading marks supplied meals. Time is absolute within each event.</p>
<h2>Glucose and disposal</h2><img src="assessment-Gp.png"
alt="Measured and forecast glucose on four representative held-out events">
<img src="assessment-U.png" alt="Measured and forecast disposal on the same events">
<details><summary>All-training insulin forecasts</summary><img src="full-insulin.png"
alt="Insulin forecasts on all events available for fitting"></details>
<h2>Closest all-training meal-shape fit</h2><p>{diagnostic_text}</p>
<p>The all-training target guard selected
<b>{escape(s["folds"]["full"]["selected"])}</b>.
This additional comparison shows the tradeoff under the shape objective alone.</p>
<img src="full-shape-insulin.png" alt="Observed, reference and meal-shape alternative">
<details><summary>All-training errors for the shape alternative</summary>
{_event_table(diagnostic, diagnostic_curves)}</details>
<h2>Family comparisons</h2>{_family_scores(s, "assessment")}
<details><summary>All-training family comparison</summary>
{_family_scores(s, "full")}</details>
<p>Each held-out comparison uses eight training events for fitting and four for
selection. On the selection events the revision must preserve or improve NMSE for
each target. Among those candidates the algorithm minimizes a score combining
overall NMSE, insulin peak timing, peak rise and final-hour change.</p>
<p><code>linear_memory</code> adds a weighted sum of delayed meal rates to insulin
production. <code>history_interaction</code> also allows the effect of a meal to
depend on the preceding meal history and on its magnitude. <code>history_joint</code>
additionally lets meal history modify how much delayed insulin action affects
disposal. <code>transit</code> splits the incoming meal between two compartments
with different fitted response times. Their outputs drive glucose and insulin.</p>
{_table(["Fold", "Held-out events", "Training selection"], fold_rows)}
<p><a href="shape-audit.json">Per-event characteristic checks</a> ·
<a href="summary.json">Experiment receipts and metrics</a></p></main></html>""")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(report(parser.parse_args().root))
