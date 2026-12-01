"""Audit meal-event forecasts from the protected pulse-history revision."""

from __future__ import annotations

import argparse
from functools import cache
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import report_t2_meal_history_revision as prior
from scripts import t2_meal_shape_audit as shape

DEFAULT = prior.DEFAULT.parent / "t2-meal-shape-revision-20261201"
COMPARISONS = (
    "parent",
    "previous_selected",
    "history_joint",
    "pulse_history",
    "protected_pulse_history",
    "protected_pulse_recovery",
    "meal_feedback",
    "selected",
)


def match_peaks(observed: list[float], predicted: list[float]) -> dict:
    """Match each measured peak at most once within the registered time tolerance."""
    m, n = len(observed), len(predicted)

    @cache
    def best(i, j):
        if i == m or j == n:
            return 0, 0.0, ()
        choices = [best(i + 1, j), best(i, j + 1)]
        delay = predicted[j] - observed[i]
        if abs(delay) <= shape.TIMING_MIN:
            count, total, pairs = best(i + 1, j + 1)
            choices.append((count - 1, total + abs(delay), ((i, j), *pairs)))
        return min(choices)

    _, _, pairs = best(0, 0)
    return {
        "pairs": [
            {
                "measured_min": observed[i],
                "forecast_min": predicted[j],
                "error_min": predicted[j] - observed[i],
            }
            for i, j in pairs
        ],
        "unmatched_measured_min": [
            x for i, x in enumerate(observed) if all(i != a for a, _ in pairs)
        ],
        "unmatched_forecast_min": [
            x for j, x in enumerate(predicted) if all(j != b for _, b in pairs)
        ],
    }


def split_audit(curves: dict, arm: str, events: dict) -> dict:
    """Measure peak alignment and decline/rebound at fixed observed times."""
    result = {}
    for key, event in events.items():
        if event["meal_count"] < 2:
            continue
        pks = event["prominent_peaks"]
        row = curves[key]
        t = np.asarray(row["time"])
        obs = np.asarray(row["observed"]["I"])
        pred = np.asarray(row["predictions"][arm]["I"])
        troughs = []
        for a, b in zip(pks["observed"][:-1], pks["observed"][1:], strict=True):
            i, j = np.searchsorted(t, (a, b))
            k = i + int(np.argmin(obs[i : j + 1]))
            troughs.append(
                {
                    "peak1": a,
                    "trough": float(t[k]),
                    "peak2": b,
                    "observed_drop": float(obs[i] - obs[k]),
                    "forecast_drop": float(pred[i] - pred[k]),
                    "observed_rebound": float(obs[j] - obs[k]),
                    "forecast_rebound": float(pred[j] - pred[k]),
                }
            )
        result[key] = {
            **pks,
            **match_peaks(pks["observed"], pks["forecast"]),
            "troughs": troughs,
        }
    return result


def summarize(curves: dict, names: tuple[str, ...]) -> dict:
    """Score all policy comparisons identically on the frozen event cohort."""
    result = {}
    for name in names:
        comparable = {
            key: row
            | {
                "predictions": {
                    "parent": row["predictions"]["parent"],
                    "selected": row["predictions"][name],
                }
            }
            for key, row in curves.items()
        }
        data = prior.audit_role(comparable)
        events = data["events"]["selected"]
        result[name] = {
            "summary": data["summary"]["selected"],
            "events": events,
            "meal_only": data["meal_only"]["selected"],
            "untreated": data["untreated_max_parent_child_difference"],
            "infusion": data["infusion_contrast"],
            "split": split_audit(curves, name, events),
        }
    return result


def _table_stats(audits: dict) -> str:
    rows = []
    for role, arms in audits.items():
        for arm, data in arms.items():
            s = data["summary"]
            m = data["meal_only"]
            rows.append(
                [
                    prior.ROLE_NAMES[role],
                    arm,
                    f"{s['nmse']:.5f}",
                    *[f"{s['target_nmse'][k]:.5f}" for k in shape.TARGETS],
                    f"{s['peak_time_mae_min']:.1f}",
                    f"{s['rise_mae']:.1f}",
                    f"{m['peak_time_mae_min']:.1f}",
                    f"{m['rise_mae']:.1f}",
                    f"{s['late_change_mae']:.2f}",
                    f"{s['end_level_mae']:.2f}",
                ]
            )
    return prior._table(
        [
            "Event use",
            "Family or policy",
            "Mean NMSE",
            "Gp NMSE",
            "I NMSE",
            "U NMSE",
            "Peak time MAE",
            "Rise MAE",
            "Meal-only peak time",
            "Meal-only rise",
            "Final-hour change MAE",
            "End level MAE",
        ],
        rows,
    )


def _checks(audits: dict) -> str:
    rows = []
    for role, arms in audits.items():
        for arm, val in arms.items():
            s = val["summary"]
            split = val["split"]
            matched = sum(len(e["pairs"]) for e in split.values())
            observed = sum(len(e["observed"]) for e in split.values())
            spurious = sum(len(e["unmatched_forecast_min"]) for e in split.values())
            rows.append(
                [
                    prior.ROLE_NAMES[role],
                    arm,
                    *[
                        f"{s['checks'][k]['matched']}/{s['checks'][k]['applicable']}"
                        for k in shape.CHECKS
                    ],
                    f"{len(s['all_meal_checks_matched'])}/{s['meal_events']}",
                    f"{matched}/{observed}",
                    spurious,
                ]
            )
    return prior._table(
        [
            "Event use",
            "Family or policy",
            *shape.CHECKS.values(),
            "All meal checks",
            "Individual split-meal peaks",
            "Extra peaks",
        ],
        rows,
    )


def _remaining(full: dict) -> str:
    errors = {
        "timing": "peak_time_error_min",
        "rise": "rise_error",
        "late_change": "late_change_error",
        "endpoint": "end_level_error",
    }
    rows = []
    for key, v in full["selected"]["events"].items():
        misses = []
        for check, met in v["checks"].items():
            if met:
                continue
            if check in errors:
                unit = "min" if check == "timing" else "pmol/L"
                misses.append(f"{shape.CHECKS[check]} {v[errors[check]]:+.2f} {unit}")
            else:
                misses.append(shape.CHECKS[check])
        if misses:
            rows.append([key, ", ".join(misses)])
    return prior._table(["Event", "Remaining error (predicted minus observed)"], rows)


def _split_table(audits: dict) -> str:
    rows = []
    for role, arms in audits.items():
        for key in arms["parent"]["split"]:
            for arm in ("parent", "previous_selected", "selected"):
                e = arms[arm]["split"][key]

                def times(x):
                    return ", ".join(f"{v:g}" for v in x) or "None"

                txt = "; ".join(
                    f"{t['observed_drop']:.1f} / {t['forecast_drop']:.1f}, "
                    f"{t['observed_rebound']:.1f} / {t['forecast_rebound']:.1f}"
                    for t in e["troughs"]
                )
                rows.append(
                    [
                        prior.ROLE_NAMES[role],
                        key,
                        arm,
                        times(e["observed"]),
                        times(e["forecast"]),
                        times([x["error_min"] for x in e["pairs"]]),
                        txt or "—",
                    ]
                )
    return prior._table(
        [
            "Event use",
            "Event",
            "Policy",
            "Observed minutes",
            "Forecast minutes",
            "Matched timing errors",
            "Drop, rebound (obs / pred)",
        ],
        rows,
    )


def error_changes(earlier: dict, current: dict) -> dict:
    """Show which events drive an aggregate NMSE change and whether errors cancel."""
    result = {}
    for target in ("all", *shape.TARGETS):
        delta = {}
        for event, old in earlier.items():
            new = current[event]
            delta[event] = (
                new["nmse"] - old["nmse"]
                if target == "all"
                else new["target_nmse"][target] - old["target_nmse"][target]
            )
        inc = {k: v for k, v in delta.items() if v > 1e-12}
        dec = {k: v for k, v in delta.items() if v < -1e-12}
        result[target] = {
            "worse": inc,
            "better": dec,
            "tied": [k for k in delta if k not in inc and k not in dec],
            "sum_gains": -sum(dec.values()),
            "sum_losses": sum(inc.values()),
        }
    return result


def _changes(audits: dict) -> str:
    rows = []
    for role, arms in audits.items():
        c = error_changes(arms["parent"]["events"], arms["selected"]["events"])
        for target, v in c.items():
            gain = min(v["better"], key=v["better"].get, default=None)
            loss = max(v["worse"], key=v["worse"].get, default=None)
            rows.append(
                [
                    prior.ROLE_NAMES[role],
                    target,
                    f"{len(v['better'])} / {len(v['tied'])} / {len(v['worse'])}",
                    f"{v['sum_gains']:.5f}",
                    f"{v['sum_losses']:.5f}",
                    f"{gain} ({v['better'][gain]:+.5f})" if gain else "—",
                    f"{loss} ({v['worse'][loss]:+.5f})" if loss else "—",
                ]
            )
    return prior._table(
        [
            "Event use",
            "NMSE",
            "Better / tied / worse",
            "Total decreases",
            "Total increases",
            "Largest decrease",
            "Largest increase",
        ],
        rows,
    )


def _plot_split(curves: dict, audits: dict, dest: Path) -> None:
    """Zoom to the period spanning the prominent peaks in the split meals."""
    events = sorted(audits["full"]["parent"]["split"])
    if not events:
        return
    fig = Figure(figsize=(13, 6.2), layout="constrained")
    axes = fig.subplots(len(prior.ROLES), len(events), squeeze=False)
    for row, role in zip(axes, prior.ROLES, strict=True):
        for ax, key in zip(row, events, strict=True):
            curve = curves[role][key]
            t = np.array(curve["time"])
            obs = np.array(curve["observed"]["I"])
            times = audits[role]["parent"]["split"][key]["observed"]
            indices = np.searchsorted(t, times)
            ax.plot(t, obs, color=prior.COLORS["observed"], label="Measured", lw=2)
            ax.scatter(
                times, obs[indices], color=prior.COLORS["observed"], s=16, zorder=4
            )
            for arm, style in (("parent", "--"), ("selected", "-.")):
                ax.plot(
                    t,
                    curve["predictions"][arm]["I"],
                    style,
                    lw=1.7,
                    color=prior.COLORS[arm],
                    label=prior.ARM_NAMES[arm],
                )
            if times:
                ax.set_xlim(max(t[0], times[0] - 38), min(t[-1], times[-1] + 45))
            ax.set_title(f"{key} · {prior.ROLE_NAMES[role]}", size=10)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Time (min)")
    fig.supylabel("Insulin (pmol/L)")
    labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(*labels, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(dest, dpi=150)


def report(root: Path) -> Path:
    summary = sealed_read(root / "summary.json")
    curves = {r: prior.load_curves(root, summary, r) for r in prior.ROLES}
    audits = {}
    for role, values in curves.items():
        comparators = tuple(
            dict.fromkeys([*COMPARISONS, summary["folds"]["full"]["shape_only"]])
        )
        audits[role] = summarize(values, comparators)
        for k, v in audits[role].items():
            if not np.isclose(
                v["summary"]["nmse"],
                summary[role][k]["metrics"]["nmse"],
                rtol=1e-10,
                atol=1e-12,
            ):
                raise ValueError("Registered and recomputed NMSE differ")
    sealed_write(
        root / "shape-audit.json",
        {
            "summary_digest": summary["artifact_sha256"],
            "roles": audits,
            "tolerances": {
                "peak_time_min": shape.TIMING_MIN,
                "prominence": shape.PROMINENCE,
                "insulin": shape.ABSOLUTE_INSULIN,
                "rise_fraction": shape.RISE_FRACTION,
            },
        },
    )
    for role in prior.ROLES:
        prior._plot(curves[role], root / f"{role}-insulin.png", "I", prior.IDS)
    _plot_split(curves, audits, root / "split-insulin.png")
    dossier = {r: prior.audit_role(c) for r, c in curves.items()}
    selections = prior._table(
        [
            "Fit",
            "Eligible choice",
            "Best shape score",
            "Selection events",
            "Assessment events",
        ],
        [
            [
                k,
                v["selected"],
                v["shape_only"],
                ", ".join(v["selection_ids"]),
                ", ".join(v["assessment_ids"]),
            ]
            for k, v in summary["folds"].items()
        ],
    )
    tables = "".join(
        f"<details><summary>{escape(prior.ROLE_NAMES[r])} per-event errors</summary>"
        f"{prior._event_table(dossier[r], curves[r])}</details>"
        for r in prior.ROLES
    )
    stats = {}
    for role, arms in audits.items():
        chosen = arms["selected"]["summary"]
        reference = arms["parent"]["summary"]
        stats[role] = (
            f"Mean NMSE {reference['nmse']:.5f} → {chosen['nmse']:.5f}, "
            f"insulin peak timing MAE {reference['peak_time_mae_min']:.1f} → "
            f"{chosen['peak_time_mae_min']:.1f} min, and rise MAE "
            f"{reference['rise_mae']:.1f} → {chosen['rise_mae']:.1f} pmol/L. "
            f"The selected forecast matched all meal characteristics on "
            f"{len(chosen['all_meal_checks_matched'])}/{chosen['meal_events']} events."
        )
    path = root / "REPORT.html"
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pulse-history meal revision</title><style>
body{{font:16px/1.5 system-ui;color:#18333a;max-width:85rem;margin:3% auto;
padding:0 3%}}
p{{max-width:86ch}}table{{border-collapse:collapse;font:14px/1.4 system-ui;width:100%}}
td,th{{border-bottom:1px solid #d3dcdd;padding:.4em;text-align:left}}
th{{background:#e9f2f2}}.scroll{{overflow:auto}}img{{max-width:100%}}
h2{{margin:2rem 0 .5rem}}summary{{cursor:pointer;font-weight:600;margin:.8rem 0}}
</style><main><h1>Can a pulse-history revision reproduce split meals?</h1>
<p>Full-data selection retained <b>{escape(summary["folds"]["full"]["selected"])}</b>.
<b>All-training replay.</b> {stats["full"]}</p>
<p><b>Grouped training assessment.</b> {stats["assessment"]}
The four grouped rotations fit eight training events, select on four and assess
the remaining four. The late recovery family was added after inspection of a pilot on
all sixteen training schedules. This reuse makes the grouped scores descriptive
development evidence, including when reporting on events omitted from a fold's fit.</p>
<h2>Forecast errors</h2>{_table_stats(audits)}
<p>Pulse timing errors are in minutes and insulin errors in pmol/L. Meal-only columns
exclude the sole insulin infusion. Each event contributes equally to mean NMSE.</p>
<h2>Which meal characteristics match?</h2>{_checks(audits)}
<p>The tolerances match the preceding study. A timing match is within 10 minutes, a rise
match is within 5 pmol/L or 10% of the measured rise, whichever is larger, and final
levels and final-hour changes must agree within 5 pmol/L. A split schedule requires all
interior maxima with prominence of at least 10 pmol/L to agree in count and time.</p>
<h2>Remaining errors with the exported model</h2>{_remaining(audits["full"])}
<h2>Observed and forecast split-meal peaks</h2>{_split_table(audits)}
<img src="split-insulin.png" alt="Insulin during all three split meals">
<p>Individual peaks are paired one-to-one within 10 minutes, maximizing the number
matched and then minimizing total timing error. Positive timing errors indicate a late
peak. For each adjacent pair of observed peaks, the table also measures the drop to the
intervening measured trough and the subsequent rebound. Forecasts use
those same three times in pmol/L. A negative value signals the opposite direction.</p>
<h2>Where did the change in mean error come from?</h2>{_changes(audits)}
<p>The totals sum changes across events before averaging. Gains on one schedule can
offset losses on another. A tie is a change of at most 10<sup>-12</sup> in NMSE.</p>
<h2>Model selection</h2>{selections}
<p><code>previous_selected</code> follows the first-round choices. Its grouped and full
forecasts use each preceding selection decision. New candidates must preserve or improve
NMSE for all three targets on both fit and selection events. Eligible models compete on
overall NMSE, peak timing, peak rise and final-hour change. All-training scores describe
models fitted and selected using the same sixteen events.</p>
<p>In the pulse-history family, take the parent's simulated insulin trajectory
<em>I</em><sub>p</sub>(t) and multiply by exp(tanh(Σ β<sub>k</sub> φ<sub>k</sub>(t))).
The 24 terms φ are causal filters of the supplied meal rate, its intensity, its
interaction with preceding meals and the interaction of meal history with infusion.
The curves can respond quickly and slowly to the same meal. Their fitted mixture
changes the insulin curve while preserving nonnegativity. The protected version
keeps fitting steps that preserve target accuracy. The late-recovery version can then
refine the late response within the same combined evaluation cap.
<code>meal_feedback</code> allows insulin
production to respond to glucose, tissue glucose, and endogenous glucose production
after meals. Each channel contributes its departure from its initial value and recent
changes. The revision also allows these responses to change insulin-dependent disposal.
Measured insulin extrema are used only to weight shape errors during fitting.</p>
<h2>Untreated and infusion controls</h2>{prior._control_table(dossier)}
<h2>Late recovery after meals</h2>{prior._late_targets(dossier)}
<h2>Whole-event insulin forecasts</h2>
<img src="assessment-insulin.png" alt="Observed, parent and selected insulin">
<details><summary>All-training replay</summary>
<img src="full-insulin.png" alt="All 16 events using full-data fits"></details>
{tables}<p><a href="shape-audit.json">Per-event shape audit</a> ·
<a href="summary.json">Forecast scores and decisions</a></p></main></html>""")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(report(parser.parse_args().root))
