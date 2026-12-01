"""Compare complete training curves after constraining pointwise insulin error."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import report_t2_meal_recovery_constraints as previous

base = previous.base
DEFAULT = previous.DEFAULT.parent / "t2-meal-curve-guard-20261201"
NAMES = {
    "parent": "Reference",
    "fixed96": "Unconstrained 96 centers",
    "constrained96": "Earlier shape calibration",
    "guarded_fixed_only": "Whole-curve fit",
    "guarded96": "Whole-curve fit allowing meal-infusion interaction",
    "selected": "Selected policy",
}


def audit(curves: dict, arm: str, population: str) -> dict:
    """Evaluate an arm with the same fit scales on the requested whole-event cohort."""
    if population not in ("all", "meal_only"):
        raise ValueError("Unknown training-event cohort")
    subset = {
        i: c
        for i, c in curves.items()
        if population == "all"
        or (np.any(c["inputs"][base.MEAL]) and not np.any(c["inputs"][base.INFUSION]))
    }
    evaluations = {
        i: base.shape.shape_event(
            c["time"],
            c["inputs"][base.MEAL],
            c["observed"],
            c["predictions"][arm],
            c["variances"],
        )
        for i, c in subset.items()
    }
    result = base.shape.shape_summary(evaluations)
    maximal = previous.worst_knot(subset, arm)
    event_max = [
        previous.worst_knot({i: c}, arm)["absolute_error"] for i, c in subset.items()
    ]
    return {
        "summary": result,
        "worst": maximal,
        "median_event_max": float(np.median(event_max)),
        "event_count": len(subset),
    }


def table(rows: dict) -> str:
    body = []
    for arm, data in rows.items():
        s = data["summary"]
        m = data["worst"]
        body.append(
            [
                NAMES[arm],
                s["events"],
                f"{len(s['all_meal_checks_matched'])}/{s['meal_events']}",
                f"{s['nmse']:.5f}",
                *[f"{s['target_nmse'][k]:.5f}" for k in base.shape.TARGETS],
                f"{s['peak_time_mae_min']:.1f}",
                f"{s['rise_mae']:.2f}",
                f"{s['late_change_mae']:.2f}",
                f"{s['end_level_mae']:.2f}",
                f"{data['median_event_max']:.2f}",
                f"{m['absolute_error']:.2f}",
                f"{m['event']} at {m['time']:g}",
            ]
        )
    return base._table(
        [
            "Model",
            "Events",
            "All insulin checks",
            "Mean NMSE",
            "Gp NMSE",
            "I NMSE",
            "U NMSE",
            "Peak time MAE (min)",
            "Rise MAE",
            "Final-hour change MAE",
            "End level MAE",
            "Median of event max. errors",
            "Worst pointwise error",
            "Event and minute",
        ],
        body,
    )


def report(root: Path) -> Path:
    summary = sealed_read(root / "summary.json")
    curves = {r: base.load_curves(root, summary, r) for r in base.ROLES}
    result = {}
    for role, items in curves.items():
        result[role] = {}
        for population in ("all", "meal_only"):
            result[role][population] = {n: audit(items, n, population) for n in NAMES}
        for n, rec in result[role]["all"].items():
            saved = summary[role][n]["metrics"]
            if not np.isclose(
                saved["nmse"], rec["summary"]["nmse"], rtol=1e-10
            ) or not np.isclose(
                saved["max_insulin_error"], rec["worst"]["absolute_error"], rtol=1e-10
            ):
                raise ValueError(
                    "Registered complete-curve errors do not match forecasts"
                )
    full = result["full"]["all"]
    bound = full["fixed96"]["worst"]
    old_worst = full["constrained96"]["worst"]
    event = curves["full"][old_worst["event"]]
    row = event["predictions"]
    predicted = row["guarded96"]["I"][old_worst["index"]]
    dose = np.trapezoid(event["inputs"][base.MEAL], event["time"])
    visual = previous.draw_witness(
        event,
        old_worst,
        {
            "fixed96": ("Unconstrained", "#996c9d", ":"),
            "constrained96": ("Earlier calibration", "#aa5e20", "--"),
            "guarded96": ("Whole-curve fit", "#046f78", "-."),
        },
        root / "declining-limb.png",
    )
    held = result["assessment"]["meal_only"]
    choice = summary["folds"]["full"]["selected"]
    final_fit = summary["folds"]["full"]

    def matches(val):
        s = val["summary"]
        return f"{len(s['all_meal_checks_matched'])}/{s['meal_events']}"

    folds = base._table(
        ["Panel", "Chosen model", "Omitted schedules"],
        [
            [k, v["selected"], ", ".join(v["assessment_ids"])]
            for k, v in summary["folds"].items()
            if k != "full"
        ],
    )
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whole-curve insulin error</title><style>
body{{font:16px/1.5 system-ui;color:#17353b;max-width:90rem;margin:2em auto;
padding:0 3%}}
p{{max-width:88ch}}.scroll{{overflow-x:auto}}img{{width:100%;max-width:850px}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}
td,th{{border-bottom:1px solid #d9dfdd;text-align:left;padding:.4em}}
th{{background:#eaf1ef}}</style><main>
<h1>Can the meal revision match both insulin peaks and the decline?</h1>
<p>The earlier calibration missed the {dose:g} g meal at minute {old_worst["time"]:g}.
It predicted {old_worst["predicted"]:.2f} pmol/L against the measured
{old_worst["measured"]:.2f}. The new whole-curve fit predicted {predicted:.2f} at the
same time, an absolute error of {abs(predicted - old_worst["measured"]):.2f} pmol/L.</p>
<img src="data:image/png;base64,{visual}" alt="Insulin decline after 150 g meal">
<p>The fitting-error limit came from the largest absolute insulin error of the
original 96-center fit across its entire fitting cohort. With all sixteen training
events, this was {bound["absolute_error"]:.2f} pmol/L on {bound["event"]} at minute
{bound["time"]:g}. The same rule was recomputed from each fold's eight fitting events.
The fit enforces this limit at recorded times.</p>
<p>The marked interval shows the earlier model's discrepancy. The maximum pointwise
insulin error across all 16 training curves changed from
{full["constrained96"]["worst"]["absolute_error"]:.2f} to
{full["guarded96"]["worst"]["absolute_error"]:.2f} pmol/L.
The new fixed family matched the full insulin checklist on {matches(full["guarded96"])}
meal events in the all-training fit and {matches(held["guarded96"])} when assessed on
the ten meal-only schedules omitted by the grouped rotations.</p>
<h2>All-training replay</h2>{table(full)}
<p>All-training selection chose <b>{choice}</b>. Its shared correction uses
{final_fit["fitted_response_coefficients"]} fitted response coefficients and
{final_fit["extra_interaction_coefficients"]} additional interaction coefficients.
Each individual-family row shows that
family applied to every schedule. The selected-policy row follows the actual choice
on each panel. Each forecast starts at the observed initial target values.</p>
<h2>Ten omitted meal-only schedules</h2>{table(held)}
<h2>All sixteen omitted events</h2>{table(result["assessment"]["all"])}
<p>Five events contain neither meal nor infusion and one combines a meal and an
infusion. Fit and selection excluded each group before its score was calculated.
Architecture and guard development used these training schedules across earlier
experiments, so these comparisons measure internal development performance.</p>
{folds}
<p>Peak timing is in minutes and all other insulin errors in pmol/L. Whole-curve
error includes every post-initialization time point, including the declining limb.
The checklist uses the same eleven meal schedules, with the extra peak count and
timing requirement on split meals.</p>
<p><a href="../t2-meal-recovery-constraints-20261201/REPORT.html">Earlier revisions</a>
 · <a href="summary.json">Sealed per-event metrics</a></p></main></html>"""
    out = root / "REPORT.html"
    out.write_text(html)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(report(parser.parse_args().root))
