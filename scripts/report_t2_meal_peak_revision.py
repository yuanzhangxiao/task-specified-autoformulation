"""Report matched small-model forecasts and the predeclared T2 acceptance criteria."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import report_t2_sustained_glucose_drive as previous
from scripts.report_t2_additive_meal_drive import EXAMPLES
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.report_t2_paired_peak_delays import number
from scripts.t2_meal_revision_fits import MEAL

DEFAULT = previous.trial.DEFAULT.parent / "t2-meal-peak-revision-v1"
FAMILIES = ("absorption", "secretion")
MODES = {
    "control": "Continued meal + glucose",
    "timing": "Timing loss",
    "fasting": "Timing + fasting reference",
    "routed": "Revised pathways",
}
STYLES = {
    "observed": ("Observed", "#202a30", "solid"),
    "control": ("Continued meal + glucose", "#ac691d", "dashed"),
    "routed": ("Revised pathways", "#007378", "dashdot"),
}


def figure(curves: dict, family: str, path: Path) -> None:
    """Compare glucose and insulin on aligned time axes for the three meal schedules."""
    fig = Figure(figsize=(12, 5.7), layout="constrained")
    axes = fig.subplots(2, 3, sharex="col", sharey="row")
    for col, (key, label) in enumerate(EXAMPLES.items()):
        curve = curves[key]
        for row, target in enumerate(("Gp", "I")):
            ax = axes[row, col]
            for start, end in meal_intervals(curve["time"], curve["inputs"][MEAL]):
                ax.axvspan(start, end, color="#e0e7dc", lw=0)
            for mode, (_, color, style) in STYLES.items():
                y = (
                    curve["observed"]
                    if mode == "observed"
                    else curve["predictions"][f"{family}_{mode}"]
                )[target]
                ax.plot(curve["time"], y, color=color, ls=style, lw=1.8)
            ax.grid(axis="y", alpha=0.18)
            if not col:
                ax.set_ylabel("Glucose (mg/kg)" if row == 0 else "Insulin (pmol/L)")
            if row:
                ax.set_xlabel("Time (min)")
            else:
                ax.set_title(label, loc="left")
    handles = [
        Line2D([], [], color=c, ls=s, label=label) for label, c, s in STYLES.values()
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(path, dpi=145)


def acceptance_table() -> str:
    """State the inherited decision rule and the units of each threshold."""
    return _table(
        ["Check", "What must pass in a fold's four selection events"],
        [
            [
                "Dominant peaks and lag",
                "Where the observed glucose and insulin maxima are unique and "
                "interior, require predicted interior maxima. Each peak time and "
                "the difference t(insulin) - t(glucose) must agree within 10 min. "
                "At least one meal must be assessable.",
            ],
            [
                "Insulin peaks after each meal schedule",
                "Main peak time within 10 min. Match the count of interior peaks "
                "with prominence ≥10 pmol/L and match each in time order within 10 "
                "min, including on split schedules.",
            ],
            [
                "Insulin rise and recovery",
                "Postmeal peak rise above onset within the larger of 5 pmol/L and "
                "10% of the measured rise. Final level and final-hour change each "
                "within 5 pmol/L where measurable.",
            ],
            [
                "First meal response",
                "From first onset to the next meal, 120 min or end of record, "
                "whichever comes first. Match the peak rise and the increases at "
                "25%, 50%, 75%, 100% of this window, each within the larger of 5 "
                "pmol/L and 10% of the measured first-window rise. Earliest "
                "first-window maximum within 10 min.",
            ],
            [
                "Fasting insulin",
                "Final-hour insulin RMSE ≤5 pmol/L on each selection event without "
                "meal or infused insulin. With no such event the check is unassessed "
                "for fasting and the model cannot be retained in that fold.",
            ],
            [
                "Whole trajectories",
                "For glucose, insulin and disposal separately, mean event NMSE "
                "over all four selection events must be ≤1.10 times the archived "
                "four-state model's NMSE for the same target and events (roundoff "
                "allowance 10⁻¹²).",
            ],
        ],
    )


def _counts(n: int, total: int) -> str:
    return f"{n}/{total}"


def outcomes(result: dict) -> str:
    rows = []
    for family in FAMILIES:
        for mode, title in MODES.items():
            arm = f"{family}_{mode}"
            groups = result["omitted"][arm]
            meal = groups["meal_only"]
            pair, split = meal["paired_peaks"], meal["checks"]["split_peaks"]
            fasting = groups["no_meal"]["fasting"]
            rows.append(
                [
                    family,
                    title,
                    number(meal["nmse"], 4),
                    *[
                        _counts(pair[k + "_within_10"], pair["applicable"])
                        for k in ("glucose", "insulin", "lag")
                    ],
                    _counts(pair["all_within_10"], pair["applicable"]),
                    _counts(split["matched"], split["applicable"]),
                    _counts(
                        meal["first_profile"]["all_passed"],
                        meal["first_profile"]["applicable"],
                    ),
                    number(fasting["last_hour_insulin_rmse"], 2),
                    _counts(
                        fasting["event_count"]
                        - len(fasting["last_hour_rmse_failures"]),
                        fasting["event_count"],
                    ),
                ]
            )
    return _table(
        [
            "Delay",
            "Revision",
            "Three-target meal NMSE",
            "Glucose peak",
            "Insulin peak",
            "Lag",
            "All three times",
            "All split peaks",
            "First profile",
            "Fasting RMSE",
            "Fasting pass",
        ],
        rows,
    )


def _selection(result: dict) -> str:
    rows, details = [], []
    decisions = result["decisions"]
    for family in FAMILIES:
        for mode, title in MODES.items():
            arm = f"{family}_{mode}"
            gates = [d["eligibility"][arm] for d in decisions.values()]
            rows.append(
                [
                    family,
                    title,
                    sum(g["timing_only"] for g in gates),
                    sum(g["insulin_checklist"] for g in gates),
                    sum(g["first_profile"] for g in gates),
                    sum(g["fasting_guard"] == "passed" for g in gates),
                    sum(not g["guard_failures"] for g in gates),
                    _counts(sum(g["all_criteria"] for g in gates), len(gates)),
                ]
            )
            for f, d in decisions.items():
                g = d["eligibility"][arm]
                s = d["selection"][arm]["all"]
                details.append(
                    [
                        f,
                        family,
                        title,
                        ", ".join(g["guard_failures"]) or "Pass",
                        g["fasting_guard"],
                        ", ".join(s["all_meal_checks_failed_ids"]) or "None",
                        _counts(
                            s["paired_peaks"]["all_within_10"],
                            s["paired_peaks"]["applicable"],
                        ),
                        _counts(
                            s["first_profile"]["all_passed"],
                            s["first_profile"]["applicable"],
                        ),
                    ]
                )
    return (
        _table(
            [
                "Delay",
                "Revision",
                "Joint timing",
                "Insulin checklist",
                "First profile",
                "Fasting assessed and passed",
                "NMSE guard",
                "All gates",
            ],
            rows,
        )
        + "<details><summary>Selection outcomes by fold and model</summary>"
        + _table(
            [
                "Fold",
                "Delay",
                "Revision",
                "NMSE guard",
                "Fasting",
                "Meal IDs failing rise, main timing, recovery or split peaks",
                "Joint timing",
                "First profile",
            ],
            details,
        )
        + "</details>"
    )


def _peak_list(points: list[float]) -> str:
    return ", ".join(number(t, 0) for t in points) or "None"


def _headline(result: dict, curves: dict) -> str:
    """Connect the meal-level gains and failures to the full-curve score."""
    groups = [
        result["omitted"]["secretion_" + m]["meal_only"] for m in ("control", "routed")
    ]
    timing = [g["paired_peaks"]["all_within_10"] for g in groups]
    recovery = [g["checks"]["late_change"]["matched"] for g in groups]
    glucose = groups[1]["paired_peaks"]["glucose_within_10"]
    small = curves["train_001"]["metrics"]["secretion_routed"]["paired_peaks"]
    examples = []
    for key in ("train_009", "train_010"):
        p = curves[key]["metrics"]["secretion_routed"]["prominent_peaks"]
        examples.append(
            f"On {EXAMPLES[key]}, recorded insulin peaks occurred at minutes "
            f"{_peak_list(p['observed'])}. The revised equation produced peaks "
            f"at {_peak_list(p['forecast'])}."
        )
    return (
        f"The revised secretion pathway passes joint peak timing on {timing[1]} "
        f"of ten omitted meal-only schedules, compared with {timing[0]} for its "
        f"control. Three-target NMSE changed from {groups[0]['nmse']:.4f} to "
        f"{groups[1]['nmse']:.4f}. Glucose peak timing passed on {glucose}/10. "
        f"The final-hour change in insulin passed on {recovery[1]}/10 "
        f"against {recovery[0]}/10 for the control. On the isolated 30 g meal "
        "the predicted lag "
        f"was {number(small['forecast']['lag_min'], 0)} minutes against "
        f"{number(small['observed']['lag_min'], 0)} measured. " + " ".join(examples)
    )


def _times(curves: dict) -> str:
    rows = []
    for event, title in EXAMPLES.items():
        c = curves[event]
        for arm in ("observed", *(f"{f}_{m}" for f in FAMILIES for m in MODES)):
            ref = c["metrics"]["absorption_control" if arm == "observed" else arm]
            side = "observed" if arm == "observed" else "forecast"
            p = ref["paired_peaks"][side]
            peak_times = ref["prominent_peaks"][side]
            label = (
                "Observed"
                if arm == "observed"
                else arm.split("_")[0] + ", " + MODES[arm.split("_")[1]]
            )
            rows.append(
                [
                    title,
                    label,
                    number(p["Gp"]["time_min"], 0),
                    number(p["I"]["time_min"], 0),
                    number(p["lag_min"], 0),
                    ", ".join(number(t, 0) for t in peak_times) or "None",
                ]
            )
    return _table(
        [
            "Schedule",
            "Model",
            "Main glucose peak",
            "Main insulin peak",
            "Insulin minus glucose",
            "Prominent insulin peaks (min)",
        ],
        rows,
    )


def conditional_glucose(root: Path, summary_hash: str) -> str:
    """Compare fixed insulin equations supplied with measured or simulated glucose."""
    path = root / "conditional.json"
    if not path.is_file():
        return ""
    audit = sealed_read(path)
    if (
        audit["summary"] != summary_hash
        or audit["parameters_refitted"]
        or audit["selection_changed"]
        or not audit["uses_target_at_future_times"]
    ):
        raise ValueError("Expected a matched fixed-coefficient glucose diagnostic")
    rows = []
    for event, label in EXAMPLES.items():
        fitted = audit["events"]["assessment"][event]["arms"]
        for mode in ("control", "routed"):
            data = fitted[f"secretion_{mode}"]["features"]
            keys = ("observed", "simulated_glucose", "observed_glucose")
            rows.append(
                [
                    label,
                    MODES[mode],
                    " / ".join(number(data[k]["lag_min"], 0) for k in keys),
                    *(_peak_list(data[k]["peak_times_min"]) for k in keys),
                ]
            )
    return (
        "<h2>Would measured glucose restore the insulin peaks?</h2>"
        "<p>For each omitted schedule we supplied measured glucose throughout "
        "the trajectory to the fitted insulin equation, holding its coefficients "
        "and the other inputs fixed. This diagnostic uses future glucose "
        "measurements and is excluded from the forecast scores and selection.</p>"
        + _table(
            [
                "Schedule",
                "Secretion model",
                "Lag in min, observed / forecast / with measured glucose",
                "Recorded insulin peaks (min)",
                "Forecast peaks",
                "Peaks with measured glucose",
            ],
            rows,
        )
        + '<p><a href="conditional.json">All conditional glucose results</a></p>'
    )


def integration_audit(root: Path, summary_hash: str) -> str:
    """Report changes in selection decisions and omitted-event feature flags."""
    path = root / "grid.json"
    if not path.exists():
        return ""
    audit = sealed_read(path)
    if audit["summary"] != summary_hash:
        raise ValueError("Integration audit belongs to a different result")
    c = audit["counts"]
    return (
        "<h2>Integration check</h2><p>Fourfold finer integration changed at least "
        "one feature verdict on "
        f"{c['omitted_event_arms_with_flips']}/{c['omitted_event_arms']} omitted "
        f"event/model and {c['selection_event_arms_with_flips']}/"
        f"{c['selection_event_arms']} selection event/model combinations. "
        f"Retention changed for {c['retention_flips']} model/fold decisions. "
        '<a href="grid.json">Detailed integration check</a></p>'
    )


def render(root: Path) -> Path:
    """Authenticate the saved forecasts and render the illustrated results."""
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
        != {f: d["artifact_sha256"] for f, d in result["decisions"].items()}
    ):
        raise ValueError("Report requires a matched, locked public-training experiment")
    curves = previous._read_curves(root, result)
    for family in FAMILIES:
        figure(curves, family, root / f"{family}-forecasts.png")
    equations = "".join(
        f"<details><summary>{escape(arm)}</summary>"
        + _table(["Component", "Equation"], sorted(eq.items()))
        + "</details>"
        for arm, eq in plan["equations"].items()
    )
    passed = sum(len(d["retained"]) for d in result["decisions"].values())
    count = len(FAMILIES) * len(MODES) * len(result["decisions"])
    grid_section = integration_audit(root, result["artifact_sha256"])
    main = root / "REPORT.html"
    main.write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Meal timing
in two small T2 models</title>
<style>body{{max-width:1150px;
margin:2rem auto;
padding:0 1.25rem;
color:#182a33;
font:16px/1.55 system-ui,sans-serif}}
 h1,h2{{line-height:1.2}}
h2{{margin-top:2rem}}
p{{max-width:95ch}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;
width:100%;
font-size:.9rem}}
td,th{{padding:.4rem .5rem;
border-bottom:1px solid #cad8d4;
text-align:left}}
th{{background:#e9f0ed}}
img{{width:100%;
height:auto}}
figure{{margin:1rem 0}}
details{{margin:1rem 0}}
summary{{cursor:pointer}}
a{{color:#096a69}}
</style>
<h1>Glucose and insulin timing after single and split meals</h1>
<p>{_headline(result, curves)}</p>
<p>{passed} of {count} fitted model/fold combinations met every selection criterion.
Each fold used eight public training events for fitting, four for selection, and four
omitted events for assessment. These previously studied rotations measure development
performance. The feature and fasting requirements apply to individual events. The
whole-trajectory requirement averages selection events separately by target.</p>
<h2>What qualifies a model?</h2>{acceptance_table()}
<p>Eligibility is decided independently for each model in each fold. It requires
every applicable feature on every meal selection event, including a meal with
administered insulin when present, plus the fasting and per-target checks. One missed
feature can exclude a model whose curves otherwise match closely. Omitted schedules
enter after these decisions are frozen.</p>
<h2>Why revise the equations?</h2>
<p>In the previous secretion-delay fit, fold 2 selection included a 30 g meal.
Observed glucose and insulin peaked at minutes 81 and 111, while the model placed
them at 100 and 104. In the same fold, two 45 g meals 60 minutes apart gave insulin
peaks at 89 and 131. The model produced one at 125. A second selection example, 30 g
followed by 60 g in fold 3, had peaks at 151 and 205 and one forecast peak at 204.
These training examples motivate preserving an early meal signal while allowing a
sustained glucose signal to act later.</p>
<p>Each five-state family starts from its earlier meal + glucose fit. The control
continues the previous loss. The timing arm adds penalties for fitted glucose and
insulin peak structure and fasting behavior. The fasting-reference arm also measures
glucose excess above the higher of initial glucose and fasting glucose. The
revised absorption arm sends the first meal absorption state to glucose and retains
the second, slower state for insulin. In the revised secretion arm, excess glucose
passes through the secretion delay while the meal signal can act immediately.
All arms within a fold and family have the same coefficient starting point
and an allowance of {plan["fit_budget_per_endpoint"]} residual evaluations.</p>
<details><summary>Registered equations</summary>{equations}</details>
<h2>Forecasts on omitted schedules</h2>{outcomes(result)}
<p>NMSE is averaged over ten meal-only schedules across glucose, insulin and
disposal. Peak and lag columns give counts within 10 minutes. The split-meal check
requires both the observed peak count and individual times. Fasting RMSE pools
insulin errors in the final hour (pmol/L), while the fasting pass count checks each
schedule separately.</p>
<h3>Delayed absorption</h3><figure><img src="absorption-forecasts.png" alt="Observed
glucose and insulin against the control and revised absorption
forecasts"><figcaption>Shading marks each meal. Glucose and insulin share the same
time axis.</figcaption></figure>
<h3>Delayed secretion</h3><figure><img src="secretion-forecasts.png" alt="Observed
glucose and insulin against the control and revised secretion forecasts"></figure>
<details><summary>Peak times for all model arms on the three plotted
schedules</summary>{_times(curves)}</details>
<h2>Which criteria excluded models?</h2><p>Each column counts folds passing the named
requirement. Each model is assessed on the same four folds. The detailed table
identifies target errors, meal schedules and unassessed fasting
checks.</p>{_selection(result)}
{conditional_glucose(root, result["artifact_sha256"])}
{grid_section}
<p><a href="plan.json">Registered method</a> · <a href="choices.json">Frozen
decisions</a> · <a href="summary.json">Full scores</a></p></html>""",
        encoding="utf-8",
    )
    return main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(render(parser.parse_args().root))
