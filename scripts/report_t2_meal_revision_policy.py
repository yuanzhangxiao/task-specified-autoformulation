"""Render the matched T2 meal-response comparison from frozen forecast receipts."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.t2_meal_forecast_metrics import summarize_events

DEFAULT = (
    Path(__file__).resolve().parents[1] / "output/t2-meal-revision-policy-20261129"
)
ARMS = {
    "restarts": "Restart parent",
    "fixed": "Fixed alternatives",
    "revision": "Guided revision",
}
COLORS = {"restarts": "#78716c", "fixed": "#007599", "revision": "#b44919"}
STYLES = {"restarts": ":", "fixed": "--", "revision": "-."}
FEATURES = (
    ("nmse", "Whole NMSE"),
    ("peak_time_mae_min", "Peak timing (min)"),
    ("rise_mae", "Peak rise"),
    ("late_change_mae", "Final-hour change"),
    ("end_level_mae", "Final level"),
)


def _number(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _table(headers, rows):
    def tr(values, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
            + "</tr>"
        )

    return (
        "<div class='scroll'><table>"
        + tr(headers, "th")
        + "".join(tr(row, "td") for row in rows)
        + "</table></div>"
    )


def _plot(curves: dict, selected: tuple[str, ...], path: Path) -> None:
    """Use the same event and axis for every strategy within each panel."""
    fig = Figure(figsize=(3.8 * len(selected), 8), constrained_layout=True)
    axes = fig.subplots(3, len(selected), sharex="col", squeeze=False)
    for col, event in enumerate(selected):
        available = {a: curves.get((a, event)) for a in ARMS}
        ref = next((v for v in available.values() if v), None)
        if ref is None:
            for ax in axes[:, col]:
                ax.set_axis_off()
            continue
        t = ref["time"]
        labels = ["Insulin (pmol/L)", "Plasma glucose (mg/kg)", "Disposal (mg/kg/min)"]
        for row, (key, label) in enumerate(zip(("I", "Gp", "U"), labels, strict=True)):
            ax = axes[row, col]
            observed = ref["observed"][key]
            ax.plot(t, observed, color="#14191d", lw=2, label="Observed")
            for arm, record in available.items():
                if record and record.get("predicted") is not None:
                    ax.plot(
                        t,
                        record["predicted"][key],
                        STYLES[arm],
                        color=COLORS[arm],
                        lw=1.7,
                        label=ARMS[arm],
                    )
            for left, right in meal_intervals(t, ref["meal_rate"]):
                ax.axvspan(left, right, color="#ecbe64", alpha=0.22)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            if not col:
                ax.set_ylabel(label)
            if not row:
                ax.set_title(event)
            if row == 2:
                ax.set_xlabel("Time (min)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
    fig.savefig(path, dpi=152)


def meal_intervals(time, meal_rate) -> list[tuple[float, float]]:
    """Mark intervals where the linearly interpolated meal input is positive."""
    t, rate = np.asarray(time), np.asarray(meal_rate)
    active = (rate[1:] > 0) | (rate[:-1] > 0)
    starts = np.flatnonzero(np.diff(np.r_[False, active].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[active, False].astype(int)) == -1) + 1
    return [(float(t[i]), float(t[j])) for i, j in zip(starts, ends, strict=True)]


def _validation(root: Path) -> str:
    """Display the four previously sealed forecasts of the single refitted model."""
    directory = root / "deployment-validation"
    if not (directory / "summary.json").exists():
        return ""
    result = sealed_read(directory / "summary.json")
    model = sealed_read(root / "deployment/model.json")
    if result["model_sha256"] != model["artifact_sha256"]:
        raise ValueError("Validation assessed a different model")
    fig = Figure(figsize=(11.5, 6.3), constrained_layout=True)
    axes = fig.subplots(2, 2, sharex=True).ravel()
    rows = []
    events = sorted(result["schedules"])
    for event, ax in zip(events, axes, strict=True):
        forecast = sealed_read(directory / "forecasts" / f"{event}.json")
        scored = sealed_read(directory / "scores" / f"{event}.json")
        if (
            result["score_receipts"][event] != scored["artifact_sha256"]
            or scored["forecast_sha256"] != forecast["artifact_sha256"]
        ):
            raise ValueError("Validation curves differ from the scored forecasts")
        times = forecast["time"]
        y = scored["observed"]["I"]
        ax.plot(times, y, color="#14191d", label="Observed")
        if not forecast["error"]:
            ax.plot(
                times,
                forecast["predicted"]["I"],
                "--",
                color=COLORS["revision"],
                label="Frozen T2 model",
            )
        for left, right in meal_intervals(times, forecast["meal_rate"]):
            ax.axvspan(left, right, color="#ecbe64", alpha=0.25)
        grams = result["schedules"][event]["meal_g"]
        ax.set_title(f"{event} · {grams:g} g")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        metrics = result["events"].get(event, {})
        rows.append(
            [
                event,
                f"{grams:g}",
                _number(metrics.get("nmse"), 4),
                _number(metrics.get("peak_time_error_min")),
                _number(metrics.get("rise_error")),
                _number(metrics.get("late_change_error")),
                _number(
                    forecast["predicted"]["I"][-1] if not forecast["error"] else None
                ),
                _number(y[-1]),
            ]
        )
    for ax in axes[::2]:
        ax.set_ylabel("Insulin (pmol/L)")
    for ax in axes[2:]:
        ax.set_xlabel("Time (min)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=2,
        frameon=False,
    )
    fig.savefig(root / "frozen-model-insulin.png", dpi=145)
    table = _table(
        [
            "Event",
            "Meal (g)",
            "NMSE",
            "Peak time error (min)",
            "Rise error",
            "Final-hour change error",
            "Final predicted",
            "Final observed",
        ],
        rows,
    )
    m = result["metrics"]
    return f"""<h2>One frozen model on official validation</h2>
<p>The glucose-dependent production family won three of four training selections.
One refit used all 16 training events. Whole-model NMSE on its four official
validation forecasts was <b>{m["nmse"]:.5f}</b>. Across the three meals,
peak timing error averaged <b>{m["peak_time_mae_min"]:.1f} min</b> and peak-rise
error averaged <b>{m["rise_mae"]:.1f} pmol/L</b> in absolute value.</p>
<img src="frozen-model-insulin.png" alt="Observed and predicted insulin
in four official validation trajectories, with ingestion intervals shaded.">
<p>Positive timing errors mean a late peak. Other signed errors are predicted
minus observed in pmol/L. All four schedules had zero administered insulin.</p>
{table}<p><a href="deployment/model.json">Equations and coefficients</a> ·
<a href="deployment-validation/summary.json">Validation scores</a></p>"""


def report(root: Path) -> Path:
    summary = sealed_read(root / "summary.json")
    choices = sealed_read(root / "choices.json")
    if choices["artifact_sha256"] != summary["choices_sha256"]:
        raise ValueError("Summary refers to a different set of choices")
    arms = summary["arms"]
    curves = {}
    for file in sorted((root / "curves").glob("*/*.json")):
        arm = file.stem
        bundle = sealed_read(file)
        if bundle["choices_sha256"] != choices["artifact_sha256"]:
            raise ValueError("Curve provenance differs from the selected models")
        for event, entry in bundle["events"].items():
            if (arm, event) in curves:
                raise ValueError("Repeated assessment event within an arm")
            curves[arm, event] = entry
    rows = []
    for arm, label in ARMS.items():
        a = arms[arm]
        m = a["metrics"]
        rows.append(
            [
                label,
                pick_coverage(a),
                *[_number(m.get(k), 4 if k == "nmse" else 2) for k, _ in FEATURES],
            ]
        )
    overall = _table(["Search strategy", "Forecasts", *(n for _, n in FEATURES)], rows)
    channels = _table(
        ["Strategy", "Glucose NMSE", "Insulin NMSE", "Disposal NMSE"],
        [
            [
                label,
                *[
                    _number(arms[arm]["metrics"].get("target_nmse", {}).get(k), 4)
                    for k in ("Gp", "I", "U")
                ],
            ]
            for arm, label in ARMS.items()
        ],
    )
    details = []
    for event in sorted({e for a in arms.values() for e in a["events"]}):
        data = [arms[a]["events"].get(event) for a in ARMS]
        record = next((r for r in data if r and r["meal_count"] > 0), None)
        if record is None:
            continue
        for key, label in (
            ("peak_time_min", "Time to peak (min)"),
            ("rise", "Peak rise (pmol/L)"),
            ("late_change", "Final-hour change (pmol/L)"),
            ("end_level", "Final insulin (pmol/L)"),
        ):
            details.append(
                [
                    event,
                    label,
                    _number(record["observed"][key]),
                    *[_number(r["predicted"][key] if r else None) for r in data],
                ]
            )
    events = _table(["Event", "Measure", "Observed", *ARMS.values()], details)
    # This descriptive split follows the observed failure, and never changes a choice.
    support_rows = []
    for arm, label in ARMS.items():
        records = arms[arm]["events"]
        without = [v for k, v in records.items() if k != "train_015"]
        m = summarize_events(without) if without else {}
        pulse = records.get("train_015", {})
        support_rows.append(
            [
                label,
                _number(m.get("nmse"), 4),
                _number(m.get("rise_mae")),
                _number(pulse.get("nmse"), 4),
                _number(pulse.get("predicted", {}).get("peak_level")),
            ]
        )
    support = _table(
        [
            "Strategy",
            "Other events NMSE",
            "Other meal rise MAE",
            "Meal + infusion NMSE",
            "Meal + infusion peak (pmol/L)",
        ],
        support_rows,
    )
    figure = "held-out-meal-forecasts.png"
    _plot(curves, ("train_003", "train_005", "train_007", "train_015"), root / figure)
    validation = _validation(root)
    page = root / "REPORT.html"
    page.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>T2 meal-response forecasts</title>
<style>
body{{margin:3rem auto;padding:0 1rem;max-width:76rem;color:#18252a;
font:16px/1.5 system-ui}}h1,h2{{line-height:1.2}}h2{{margin-top:2rem}}
p,figcaption{{max-width:78ch}}.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;margin:.5rem 0 1rem}}
th,td{{border-bottom:1px solid #d4dadd;text-align:right;padding:.45rem .8rem}}
td:first-child,th:first-child{{text-align:left}}th{{background:#eef3f4}}
img{{width:100%}}figure{{margin:1rem 0}}
</style><h1>Predicting insulin after a meal</h1>
{validation}<h2>Comparing search strategies</h2>
<p>Every strategy started with the same parent and received two more fitting
attempts per fold. Four complete training events selected a candidate.
Four other events assessed the frozen choice. Across the four splits,
each of the 16 events was assessed once per strategy.</p>
<h3>Internal held-out forecast errors</h3>{overall}
<p>NMSE averages the three targets and then events. Insulin features use
mean absolute error over meal events. Rise, final-hour change and final level
are in pmol/L. Peak timing runs from the beginning of the first meal to the
dominant subsequent peak, which may follow a later meal on multi-meal events.
Final-hour change is the final value minus the value 60 minutes earlier.</p>
{channels}<h2>Shifted meals, a large meal and an insulin pulse</h2>
<figure><img src="{figure}" alt="Observed and forecast insulin, glucose and
disposal under four meal schedules.">
<figcaption>Left to right: 90 g at the start, 150 g at the start, 90 g
at minute 120, and 90 g with an insulin infusion. Shading marks ingestion.
Each curve uses the model selected for its split. Identical curves can
overlay.</figcaption></figure>
<h2>Where the large forecast error came from</h2>
<p>The only meal with administered insulin was held out from the fitting
panel used to predict it. The free infusion gain multiplies zero at every
fitting time on that panel. The observed insulin peak on the held-out event
was 297.66 pmol/L. This descriptive breakdown retains the combined meal
and infusion in the primary results above.</p>{support}
<h2>Observed and predicted insulin by meal event</h2>{events}
<p><a href="choices.json">Frozen choices and attempted families</a> ·
<a href="summary.json">All event scores</a> ·
<a href="plan.json">Experiment plan</a></p></html>""")
    return page


def pick_coverage(arm: dict) -> str:
    return f"{arm['assessment_qualified']}/{arm['assessment_attempted']}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(report(parser.parse_args().root))
