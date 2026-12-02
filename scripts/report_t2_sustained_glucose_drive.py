"""Render output superposition and the matched five-state ODE forecasts."""

from __future__ import annotations

import argparse
import os
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_t2_additive_meal_drive as prior
from scripts import run_t2_sustained_glucose_drive as trial
from scripts.report_t2_additive_meal_drive import EXAMPLES
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.report_t2_paired_peak_delays import number
from scripts.t2_meal_revision_fits import MEAL

MODES = {
    "gated": "Original",
    "additive": "Meal",
    "glucose": "Glucose",
    "combined": "Meal + glucose",
    "superposed": "Original + meal",
}
STYLES = {
    "observed": ("Observed", "#151c22", "-"),
    "gated": ("Original", "#956824", "--"),
    "glucose": ("Glucose", "#286a86", "-."),
    "combined": ("Meal + glucose", "#9b4168", ":"),
    "superposed": ("Original + meal", "#34745d", "-."),
}


def forecast_figure(
    curves: dict, target: str, modes: tuple[str, ...], path: Path
) -> None:
    """Plot the same schedules as the previous report under the refitted ODEs."""
    fig = Figure(figsize=(12, 5.6), constrained_layout=True)
    axes = fig.subplots(2, 3, sharex="col", sharey="col")
    for j, (event, title) in enumerate(EXAMPLES.items()):
        c = curves[event]
        for k, family in enumerate(("absorption", "secretion")):
            ax = axes[k, j]
            for start, end in meal_intervals(c["time"], c["inputs"][MEAL]):
                ax.axvspan(start, end, color="#e2e9dc", lw=0)
            for mode in ("observed", *modes):
                y = (
                    c["observed"]
                    if mode == "observed"
                    else c["predictions"][f"{family}_{mode}"]
                )
                _, color, style = STYLES[mode]
                ax.plot(c["time"], y[target], color=color, ls=style, lw=1.8)
            ax.grid(axis="y", alpha=0.20)
            if not k:
                ax.set_title(title, loc="left")
            if not j:
                ax.set_ylabel(
                    f"{family.capitalize()} delay\n"
                    + (
                        "Insulin (pmol/L)"
                        if target == "I"
                        else "Plasma glucose (mg/kg)"
                    )
                )
            if k:
                ax.set_xlabel("Minutes")
    handles = [
        Line2D([], [], color=STYLES[m][1], ls=STYLES[m][2], label=STYLES[m][0])
        for m in ("observed", *modes)
    ]
    fig.legend(
        handles=handles, loc="outside upper center", ncols=len(handles), frameon=False
    )
    fig.savefig(path, dpi=145)


def _ode_outcomes(result: dict) -> str:
    rows = []
    for family in ("absorption", "secretion"):
        for mode, title in MODES.items():
            arm = family + "_" + mode
            groups = result["omitted"][arm]
            meals = groups["meal_only"]
            early = meals["first_meal"]
            timing = meals["paired_peaks"]
            strict = sum(arm in d["retained"] for d in result["decisions"].values())
            rows.append(
                [
                    family,
                    title,
                    number(meals["target_nmse"]["I"], 4),
                    number(meals["nmse"], 4),
                    f"{early['matched']}/{early['applicable']}",
                    meals["first_profile"]["early_passed"],
                    meals["first_profile"]["late_passed"],
                    meals["first_profile"]["all_passed"],
                    f"{timing['all_within_10']}/{timing['applicable']}",
                    number(timing["lag_mae_min"]),
                    f"{strict}/{len(result['decisions'])}",
                ]
            )
    return _table(
        [
            "Delay",
            "Insulin drive",
            "Insulin NMSE",
            "Three-target NMSE",
            "First rise",
            "Early phase / 10",
            "Late phase / 10",
            "First profile / 10",
            "Both peaks and lag",
            "Mean |lag error| (min)",
            "Eligible folds",
        ],
        rows,
    )


def _example_table(c: dict) -> str:
    event = next(iter(c["metrics"].values()))
    truth = event["paired_peaks"]["observed"]
    rows = [
        [
            "Observed",
            " ",
            number(event["first_meal"]["observed_rise"]),
            *(number(truth[k]["time_min"], 0) for k in ("Gp", "I")),
            number(truth["lag_min"], 0),
        ]
    ]
    for family in ("absorption", "secretion"):
        for mode, name in MODES.items():
            m = c["metrics"][f"{family}_{mode}"]
            p = m["paired_peaks"]["forecast"]
            rows.append(
                [
                    family,
                    name,
                    number(m["first_meal"]["predicted_rise"]),
                    *(number(p[k]["time_min"], 0) for k in ("Gp", "I")),
                    number(p["lag_min"], 0),
                ]
            )
    return _table(
        [
            "Delay",
            "Drive",
            "First insulin rise (pmol/L)",
            "Glucose peak (min)",
            "Insulin peak (min)",
            "Insulin minus glucose peak time (min)",
        ],
        rows,
    )


def _term_removal(audit: dict, ids: list[str]) -> str:
    rows = []
    for family in ("absorption", "secretion"):
        for case, label in (
            ("both", "Both present"),
            ("without_meal_term", "Remove meal"),
            ("without_glucose_term", "Remove glucose"),
            ("without_either", "Remove both"),
        ):
            effects = [audit["conditional_effects"][family][i][case] for i in ids]
            small = audit["conditional_effects"][family]["train_001"][case]
            rows.append(
                [
                    family,
                    label,
                    number(np.mean([v["insulin_nmse"] for v in effects]), 4),
                    number(small["rise"]),
                    ", ".join(f"{p:g}" for p in small["insulin_peaks_min"]) or "None",
                ]
            )
    return _table(
        [
            "Delay",
            "Basal branch at joint-fit coefficients",
            "Mean insulin NMSE, ten meals",
            "30 g insulin rise (pmol/L)",
            "30 g prominent insulin peaks (min)",
        ],
        rows,
    )


def _limits(result: dict) -> str:
    rows = []
    for family in ("absorption", "secretion"):
        for mode, name in MODES.items():
            g = result["omitted"][f"{family}_{mode}"]
            fast = g["no_meal"]["fasting"]
            rows.append(
                [
                    family,
                    name,
                    number(fast["last_hour_insulin_rmse"], 2),
                    len(fast["last_hour_rmse_failures"]),
                    number(g["infusion"]["nmse"], 4),
                    *(
                        number(g["meal_only"]["target_nmse"][k], 4)
                        for k in ("Gp", "I", "U")
                    ),
                ]
            )
    return _table(
        [
            "Delay",
            "Drive",
            "Fasting final-hour insulin RMSE",
            "Fasting failures",
            "Meal + infusion NMSE",
            "Meal glucose NMSE",
            "Meal insulin NMSE",
            "Meal disposal NMSE",
        ],
        rows,
    )


def _fasting_replay(root: Path, source_hash: str) -> str:
    audit = sealed_read(root / "fasting-anchor-audit.json")
    if (
        audit["summary"] != source_hash
        or audit["refitted"]
        or audit["selection_changed"]
    ):
        raise ValueError("Expected the fixed-coefficient fasting replay")
    values = []
    for role, arms in audit["groups"].items():
        for arm, modes in arms.items():
            for k, anchor in zip(
                ("initial", "initial_or_fasting"), audit["thresholds"], strict=True
            ):
                g = modes[k]
                m = g["no_meal"]["fasting"]
                values.append(
                    [
                        role,
                        arm,
                        anchor,
                        number(m["last_hour_insulin_rmse"], 2),
                        len(m["last_hour_rmse_failures"]),
                        number(g["meal_only"]["nmse"], 5),
                    ]
                )
    return _table(
        [
            "Events",
            "Model",
            "Glucose threshold",
            "Final-hour fasting RMSE",
            "Failed fasting schedules",
            "Three-target meal NMSE",
        ],
        values,
    )


def _unit_comparison(archive: Path) -> str:
    """Compare insulin concentrations at the observed peaks."""
    summary = sealed_read(archive / "summary.json")
    values = []
    for i, event_name in EXAMPLES.items():
        rec = sealed_read(archive / "curves" / "omitted" / f"{i}.json")
        if rec["inputs"]["choices"] != summary["choices"]:
            raise ValueError("Archived predictions differ from the original comparison")
        curve = rec["value"]
        obs = np.asarray(curve["observed"]["I"])
        metrics = curve["metrics"]["absorption_gated"]
        for peak in metrics["prominent_peaks"]["observed"]:
            t = list(curve["time"]).index(peak)
            for family in ("absorption", "secretion"):
                old, revised = (
                    curve["predictions"][family + "_" + m]["I"][t]
                    for m in ("gated", "additive")
                )
                values.append(
                    [
                        event_name,
                        number(peak, 0),
                        family,
                        number(obs[t]),
                        number(old),
                        number(revised),
                        number(old + revised - obs[0]),
                    ]
                )
    return _table(
        [
            "Schedule",
            "Minute",
            "Delay",
            "Observed I",
            "Original",
            "Revised",
            "Sum above initial I",
        ],
        values,
    )


def _read_curves(root: Path, summary: dict) -> dict:
    """Require each omitted curve to belong to its locked fold."""
    result = {}
    for fold, d in summary["decisions"].items():
        for event in d["assessment_ids"]:
            rec = sealed_read(root / "curves" / "omitted" / f"{event}.json")
            if event in result or rec["inputs"] != {
                "choices": summary["choices"],
                "fold": fold,
                "event": event,
            }:
                raise ValueError("Unexpected or duplicated omitted curve")
            result[event] = rec["value"]
    return result


def _schedule_profiles(curves: dict) -> str:
    captions = []
    for event, title in EXAMPLES.items():
        c = curves[event]
        w = c["metrics"]["absorption_gated"]["first_meal"]
        at = np.linspace(w["onset"], w["end"], 5)
        cols = [["Observed", c["observed"]["I"]]]
        for family in ("absorption", "secretion"):
            for mode in MODES:
                cols.append(
                    [
                        f"{family}, {MODES[mode]}",
                        c["predictions"][f"{family}_{mode}"]["I"],
                    ]
                )
        data = []
        for name, v in cols:
            points = np.interp(at, c["time"], v)
            data.append([name, *[number(x) for x in points[1:] - points[0]]])
        captions.append(
            "<details><summary>"
            + escape(title)
            + "</summary>"
            + _table(
                ["Insulin increase (pmol/L)", *[f"Minute {t:g}" for t in at[1:]]], data
            )
            + "</details>"
        )
    return "".join(captions)


def _relative_file(source: Path, root: Path) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    return escape(os.path.relpath(source, root), quote=True)


def _sum_section(archive: Path, root: Path, source_hash: str) -> str:
    src = archive / "summary.json"
    review = sealed_read(src)
    if review["source"] != source_hash:
        raise ValueError("Superposition analysis used different archived models")
    table = []
    groups = review["groups"]
    for family in ("absorption", "secretion"):
        for mode, title in (
            ("gated", "Original forecast"),
            ("additive", "Revised forecast"),
            ("sum", "Sum above initial insulin"),
            ("meal_sum", "Sum of conditional meal effects"),
            ("weighted_gated", "Original with fitted weight"),
            ("weighted_additive", "Revised with fitted weight"),
            ("weighted_sum", "Two fitted weights"),
        ):
            small, all_meals = (
                groups[key][family][mode] for key in ("single_30g", "meal_only")
            )
            table.append(
                [
                    family,
                    title,
                    number(small["insulin_nmse"], 4),
                    number(all_meals["insulin_nmse"], 4),
                    number(all_meals["insulin_mae"], 1),
                ]
            )
    figure = _relative_file(archive / "insulin-sums.png", root)
    return (
        _table(
            [
                "Delay",
                "Insulin output",
                "Single 30 g NMSE",
                "Ten meal NMSE",
                "Ten meal MAE (pmol/L)",
            ],
            table,
        )
        + f'<figure><img src="{figure}" alt="Sum and measured insulin"></figure>'
        + "<p>The weighted comparison estimates nonnegative weights from the eight "
        "fitting events per fold. Each single-forecast control has its own weight. "
        "The conditional comparison removes the meal input from each model with "
        "supplied auxiliaries fixed, then adds the two meal effects to one background "
        "trajectory. These comparisons score insulin alone. "
        + f'<a href="{_relative_file(src, root)}">Scores and fitted weights</a></p>'
    )


def render(root: Path, curve_audit: Path, archived_models: Path) -> Path:
    result, choices, plan, terms = (
        sealed_read(root / name)
        for name in ("summary.json", "choices.json", "plan.json", "terms-and-grid.json")
    )
    if (
        result["official_validation_accessed"]
        or result["test_accessed"]
        or result["choices"] != choices["artifact_sha256"]
        or not result["plan"] == choices["plan"] == plan["artifact_sha256"]
        or terms["summary"] != result["artifact_sha256"]
    ):
        raise ValueError(
            "Forecast or term-removal evidence differs from the locked plan"
        )
    curves = _read_curves(root, result)
    forecast_figure(
        curves, "I", ("gated", "glucose", "combined"), root / "insulin-recruitment.png"
    )
    forecast_figure(
        curves, "Gp", ("gated", "glucose", "combined"), root / "glucose-recruitment.png"
    )
    forecast_figure(
        curves, "I", ("gated", "superposed"), root / "insulin-coexistence.png"
    )
    group = result["omitted"]["absorption_gated"]["meal_only"]
    ids = list(group["event_nmse"])
    changed = [
        (arm, i, v["changed_checks"])
        for arm, events in terms["grid"].items()
        for i, v in events.items()
        if v["changed_checks"]
    ]
    count = sum(len(events) for events in terms["grid"].values())
    decisions = _table(
        ["Fold", "Models meeting every selection criterion"],
        [
            [name, ", ".join(d["retained"]) or "None"]
            for name, d in result["decisions"].items()
        ],
    )
    changes = (
        _table(
            ["Model", "Schedule", "Changed checks"],
            [[a, i, ", ".join(flags)] for a, i, flags in changed],
        )
        if changed
        else ""
    )
    superposition = _sum_section(
        curve_audit,
        root,
        sealed_read(archived_models / "summary.json")["artifact_sha256"],
    )
    example = curves["train_001"]["metrics"]["secretion_combined"]
    first = example["first_meal"]
    peak = example["paired_peaks"]
    term = terms["conditional_effects"]["secretion"]["train_001"]
    lead = (
        f"On the isolated 30 g meal, the secretion model with both terms predicted "
        f"a rise of {first['predicted_rise']:.1f} pmol/L against "
        f"{first['observed_rise']:.1f} observed. Its insulin peak came at minute "
        f"{peak['forecast']['I']['time_min']:.0f} against "
        f"{peak['observed']['I']['time_min']:.0f} observed. Its glucose peak came at "
        f"minute {peak['forecast']['Gp']['time_min']:.0f} against "
        f"{peak['observed']['Gp']['time_min']:.0f} observed."
    )
    ablation = (
        "On this 30 g meal, suppressing the basal meal term in that secretion fit "
        f"gave a rise of {term['without_meal_term']['rise']:.1f} pmol/L. "
        "Suppressing the basal glucose term instead gave a rise of "
        f"{term['without_glucose_term']['rise']:.1f} pmol/L. The fitted glucose "
        "response alone accounted for almost the entire rise in this example."
    )
    report = root / "REPORT.html"
    report.write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fast and sustained insulin responses</title>
<style>
body{{max-width:1120px;margin:2rem auto;padding:0 1.4rem;color:#182b31;
font:16px/1.55 system-ui,sans-serif}} h1,h2{{line-height:1.2}} h2{{margin-top:2.2rem}}
p{{max-width:94ch}} img{{width:100%;height:auto}} table{{border-collapse:collapse;
width:100%;font-size:.9rem}} td,th{{padding:.38rem .5rem;
border-bottom:1px solid #cddcd9;
text-align:left}} th{{background:#edf2f0}} .scroll{{overflow-x:auto}} a{{color:#176778}}
details{{margin:1rem 0}} summary{{cursor:pointer}} code{{font-size:1.04em}}
</style><h1>Can one small model explain both phases of the insulin rise?</h1>
<p>{lead} {ablation}</p>
<h2>Adding the two previously fitted curves</h2>
<p>Both archived models start with the same observed insulin. Adding their increases
gives <code>I_sum(t) = I_original(t) + I_revised(t) - I(0)</code>.
Both also respond to the same meal, so their later responses can overlap.</p>
<p>The isolated 30 g meal was the only meal-only schedule where the sum lowered
insulin NMSE below both component forecasts for either hypothesis. On larger
and split meals the two predictions often rose at the same time.
Learning their weights brought the error close to the original-only fit.</p>
{superposition}
<details><summary>Insulin at the observed peaks in the three plotted schedules</summary>
<p>All concentrations are in pmol/L.</p>{_unit_comparison(archived_models)}</details>
<h2>Fitting fast and sustained responses inside one ODE</h2>
<p>Each model has five differential states and 18 coefficients. All use
<code>τ dI/dt = D - I</code>. The original drive is <code>D = max(B,H)</code>,
where B is glucose-dependent basal production and H is stimulated production.
J is the existing nonnegative meal signal. K is proportional to the positive
increase in simulated glucose above its observed initial level. K reuses the
glucose coefficient in H. Both signals can act on the basal branch in the
meal + glucose equation. In the original + meal equation J also acts
while H is active.</p>
{
            _table(
                ["Drive", "Production target D"],
                [
                    ["Original", "max(B,H)"],
                    ["Meal", "max(B+J,H)"],
                    ["Glucose", "max(B+K,H)"],
                    ["Meal + glucose", "max(B+J+K,H)"],
                    ["Original + meal", "max(B,H)+J"],
                ],
            )
        }
<p>Each of four folds used eight fitting events and four selection events.
Within each delay hypothesis all five equations shared the same starting vector,
objective and 1,200-evaluation allowance. The objective included insulin at four
equally spaced times after the first meal, through the next meal or 120 minutes
or the end of the trace. Only supplied inputs, auxiliaries and observed glucose
and insulin initial values enter the forecast. All selection decisions were locked
before rating the four omitted schedules per fold. These public training events
have also informed earlier rounds of method development.</p>
{_ode_outcomes(result)}
<p>NMSE is averaged over ten omitted meal-only events. Joint timing requires both
dominant peaks and their time difference to fall within ten minutes. Each
model had an independent opportunity to meet the full selection criteria.
The previously archived four-state model scored three-target NMSE
{number(result["omitted"][prior.primary.OLD]["meal_only"]["nmse"], 4)} on the same
ten meals. Its original fit gives a historical reference for whole-curve error.</p>
<figure><img src="insulin-recruitment.png" alt="Insulin on single and split meals">
<figcaption>The shaded intervals show the ten-minute meal inputs. Each column uses
the same y-axis for both delay hypotheses.</figcaption></figure>
<details open><summary>Peak times on the 30 g single meal</summary>{
            _example_table(curves["train_001"])
        }</details>
<p>Insulin rises at four times within the first meal response are listed below.</p>
{_schedule_profiles(curves)}
<details><summary>Simulated glucose on the same schedules</summary>
<img src="glucose-recruitment.png" alt="Glucose forecasts"></details>
<details><summary>Adding the meal term while original stimulation is active</summary>
<img src="insulin-coexistence.png" alt="ODE forecasts with simultaneous drives">
</details>
<h2>What each fitted term contributes</h2>
<p>In the fitted meal + glucose model, turn off each added term on the basal
branch while freezing every coefficient. Glucose and meal stimulation in H
remain active.
The changes measure how the fitted equation uses each term.</p>
{_term_removal(terms, ids)}
<h2>Selection, fasting and infusion</h2>{decisions}
<details><summary>Fasting, the single infused schedule and all target errors</summary>{
            _limits(result)
        }
<p>The direct infusion coefficient in the fold omitting the infused event was held at
its inherited value. All eight fitting events in that fold had zero infusion.</p>
</details>
<h2>Why glucose returning to fasting level can look like a meal</h2>
<p>A schedule starting below normal fasting glucose can show a positive increase
from its initial level without any meal. In a diagnostic after the matched fits,
we let K respond only above the higher of initial glucose and the shared fasting
glucose level estimated in that fold. The same coefficients generated both
forecasts. Original selection decisions are preserved.</p>
{_fasting_replay(root, result["artifact_sha256"])}
<p>This corrected the omitted low-initial-glucose overshoot for the
absorption model with glucose recruitment. The secretion model with both terms
still underpredicted glucose and insulin on two fasting schedules.
<a href="fasting-anchor-audit.json">Per-schedule fasting replay</a></p>
<p>Fourfold finer integration changed a feature verdict in {len(changed)} of {count}
omitted forecasts.</p>{changes}
<p><a href="plan.json">Experiment plan</a> ·
<a href="summary.json">Results and selection decisions</a> ·
<a href="terms-and-grid.json">Term removals and integration audit</a></p></html>""",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    parser.add_argument(
        "--curve-audit",
        type=Path,
        default=prior.DEFAULT.parent / "t2-insulin-superposition-v1",
    )
    parser.add_argument("--previous", type=Path, default=prior.DEFAULT)
    args = parser.parse_args()
    print(render(args.root, args.curve_audit, args.previous))
