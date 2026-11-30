"""Plot paired trajectories and report the measured effect of the basal insulin term."""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.audit_t2_basal_effect import DEFAULT
from scripts.report_t2_meal_revision_policy import _number, _table, meal_intervals

ARMS = ("parent", "basal")
MEASURES = [
    ("nmse", "Whole-trajectory NMSE"),
    ("fasting_mae", "Fasting insulin MAE (pmol/L)"),
    ("peak_time_mae_min", "Peak timing MAE (min)"),
    ("rise_mae", "Peak rise MAE (pmol/L)"),
    ("late_change_mae", "Final-hour change MAE (pmol/L)"),
    ("end_level_mae", "Final insulin MAE, meal events (pmol/L)"),
]


def validation_curves(dest: Path, summary: dict) -> dict:
    """Verify that the models, plotted forecasts and observed traces are paired."""
    result = {}
    for event in summary["common_events"]:
        traces = {}
        for arm in ARMS:
            record = sealed_read(dest / arm / "scores" / f"{event}.json")
            forecast = sealed_read(dest / arm / "forecasts" / f"{event}.json")
            if (
                record["artifact_sha256"]
                != summary["arms"][arm]["score_receipts"][event]
                or record["forecast_sha256"] != forecast["artifact_sha256"]
            ):
                raise ValueError("Forecast differs from paired assessment")
            traces[arm] = forecast["predicted"]
            if arm == "parent":
                traces.update(
                    time=forecast["time"],
                    meal=forecast["meal_rate"],
                    observed=record["observed"],
                )
            elif (
                record["observed"] != traces["observed"]
                or forecast["time"] != traces["time"]
            ):
                raise ValueError(
                    "Target observations or time grids differ between arms"
                )
        result[event] = traces
    return result


def _plot(curves: dict, schedules: dict, path: Path) -> None:
    fig = Figure(figsize=(11, 6.4), constrained_layout=True)
    axes = fig.subplots(2, 2, sharex=True)
    colors = {"observed": "#151c21", "parent": "#9a6139", "basal": "#00798a"}
    styles = {"observed": "-", "parent": ":", "basal": "--"}
    labels = {
        "observed": "Observed",
        "parent": "Refitted parent",
        "basal": "Basal model",
    }
    for event, ax in zip(sorted(schedules), axes.flat, strict=True):
        ax.set_title(f"{event} · {schedules[event]['meal_g']:g} g")
        if event not in curves:
            ax.text(0.1, 0.5, "No paired qualified forecast", transform=ax.transAxes)
            continue
        rec = curves[event]
        for side in colors:
            ax.plot(
                rec["time"],
                rec[side]["I"],
                styles[side],
                lw=1.8,
                color=colors[side],
                label=labels[side],
            )
        for start, end in meal_intervals(rec["time"], rec["meal"]):
            ax.axvspan(start, end, color="#d4ab4b", alpha=0.16)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Insulin (pmol/L)")
    for ax in axes[-1]:
        ax.set_xlabel("Time (min)")
    legend_ax = next((ax for ax in axes.flat if ax.get_lines()), None)
    if legend_ax is not None:
        fig.legend(
            *legend_ax.get_legend_handles_labels(),
            loc="outside upper center",
            ncols=3,
            frameon=False,
        )
    fig.savefig(path, dpi=150)


def _measure_table(result: dict, extra=()) -> str:
    rows = []
    for key, label in [*MEASURES, *extra]:
        if "paired" in result:
            values = [result["paired"].get(key, {}).get(arm) for arm in ARMS]
        else:
            values = [result["arms"][arm]["metrics"].get(key) for arm in ARMS]
        digits = {"nmse": 5, "premeal_onset_mae": 4}.get(key, 2)
        rows.append([label, *(_number(x, digits) for x in values)])
    return _table(["Measure", "Refitted parent", "Basal model"], rows)


def report(root: Path) -> Path:
    dest = root / "official-validation"
    validation = sealed_read(dest / "summary.json")
    internal = sealed_read(root / "summary.json")
    audit = sealed_read(root / "fixed-coefficients.json")
    for arm in ARMS:
        model = sealed_read(root / "deployment" / arm / "model.json")
        if validation["models"][arm] != model["artifact_sha256"] or (
            audit["models"][arm] != model["artifact_sha256"]
        ):
            raise ValueError("Audits refer to different fitted models")
    curves = validation_curves(dest, validation)
    figure = "validation-insulin.png"
    _plot(curves, validation["schedules"], root / figure)
    events = []
    for event in validation["common_events"]:
        arms = [validation["arms"][a]["events"][event] for a in ARMS]
        if arms[0]["meal_count"]:
            for k, label in (
                ("peak_time_min", "Time to peak (min)"),
                ("peak_level", "Peak level (pmol/L)"),
                ("rise", "Peak rise (pmol/L)"),
                ("late_change", "Final-hour change (pmol/L)"),
            ):
                events.append(
                    [
                        event,
                        label,
                        _number(arms[0]["observed"][k]),
                        *(_number(a["predicted"][k]) for a in arms),
                    ]
                )
        events.append(
            [
                event,
                "Final insulin (pmol/L)",
                _number(arms[0]["final_insulin_observed"]),
                *(_number(a["final_insulin_predicted"]) for a in arms),
            ]
        )
    event_table = _table(
        ["Event", "Measure", "Observed", "Refitted parent", "Basal model"], events
    )
    extra = [
        ("premeal_onset_mae", "Insulin MAE at delayed meal onset (pmol/L)"),
        ("control_rmse", "No-meal insulin RMSE (pmol/L)"),
    ]
    witnesses = audit["training_floor_witnesses"]
    event_id = max(witnesses, key=lambda key: witnesses[key]["error_lower_bound"])
    witness = witnesses[event_id]
    calibration = audit["basal_level"]
    score_rows = []
    for case, title in (
        ("parent", "Refitted parent"),
        ("basal_fixed", "Parent coefficients with basal term"),
        ("basal_refit", "Refitted basal model"),
    ):
        m = audit["metrics"][case]
        score_rows.append(
            [
                title,
                _number(m["nmse"], 5),
                _number(m["control_rmse"]),
                _number(m["rise_mae"]),
            ]
        )
    attribution = _table(
        ["Fitting-event replay", "Whole NMSE", "Fasting control RMSE", "Peak rise MAE"],
        score_rows,
    )
    quality = ", ".join(
        f"{a} {v['qualified']}/{v['attempted']}" for a, v in validation["arms"].items()
    )
    output = root / "REPORT.html"
    output.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Basal insulin in the T2 meal forecasts</title>
<style>
body{{max-width:72rem;margin:2.6rem auto;padding:0 1.2rem;color:#14232b;
font:16px/1.5 system-ui}}h1,h2{{line-height:1.2}}h2{{margin-top:2rem}}
p{{max-width:78ch}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse}}
th,td{{padding:.42rem .75rem;border-bottom:1px solid #ced9db;text-align:right}}
th{{background:#eff4f4}}:is(th,td):first-child{{text-align:left}}img{{width:100%}}
</style><h1>Basal insulin in the T2 meal forecasts</h1>
<p>Both models share the meal and glucose pathways. The basal model estimates a
shared fasting concentration from training events and approaches that level when
stimulation is low. The full-training estimate was {calibration:.2f} pmol/L.</p>
<h2>Four official validation forecasts</h2>
<p>Both models were refitted with three starts under the same budget.
Qualified forecasts: {quality}. Shading marks ingestion. None of these four
previously used validation schedules included an insulin infusion.
Each arm uses one frozen model.</p>
<img src="{figure}" alt="Measured and predicted insulin on three meals and a
no-meal control under the two frozen models.">
{_measure_table(validation, extra)}<h2>Insulin levels and timing</h2>
<p>Time to peak runs from the onset of the first meal to the dominant subsequent
insulin peak. Peak rise is relative to the forecast or observation at onset.</p>
{event_table}<h2>Internal held-out training events</h2>
<p>Each of the 16 training events was assessed once per strategy. Each forecast
used a start selected on four other events, with eight events used for fitting.
These split-specific fits differ from the models used on official validation.</p>
{_measure_table(internal)}<h2>Changing only basal production</h2>
<p>The middle row uses the parent coefficients with basal production switched on.
All three rows use the 16 fitting trajectories.</p>{attribution}
<p>When observed initial insulin is at or above the basal concentration, this
equation cannot descend below that concentration. In {event_id}, the measurement
at minute {witness['time_min']:g} is {witness['observed_min']:.2f} pmol/L.
With the training-calibrated basal level, any fit of the other coefficients
must miss this point by at least {witness['error_lower_bound']:.2f} pmol/L.</p>
<p><a href="deployment/basal/model.json">Basal equations and fitted parameters</a>
 · <a href="deployment/parent/model.json">Matched parent</a>
 · <a href="official-validation/summary.json">Paired validation scores</a>
 · <a href="fixed-coefficients.json">Fixed-coefficient replay</a></p></html>""")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(report(parser.parse_args().root))
