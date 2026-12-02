"""Compare two measured-insulin response shapes by replaying archived training folds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.optimize import nnls

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import report_t2_additive_meal_drive as archived
from scripts import run_t2_additive_meal_drive as trial

DEFAULT = trial.DEFAULT.parent / "t2-insulin-superposition-v1"
FAMILIES = ("absorption", "secretion")
MODES = (
    "gated",
    "additive",
    "sum",
    "meal_sum",
    "weighted_gated",
    "weighted_additive",
    "weighted_sum",
)


def excursions(gated: np.ndarray, additive: np.ndarray, initial: float) -> np.ndarray:
    """Calculate departures from the measured common insulin initial condition."""
    columns = np.column_stack((gated, additive)) - initial
    if (
        len(columns) < 2
        or not np.isfinite(columns).all()
        or not np.allclose(columns[0], 0.0, rtol=0, atol=1e-8)
    ):
        raise ValueError(
            "Require two finite forecasts with the recorded initial insulin"
        )
    return columns


def calibrate(cases: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Learn weights from insulin alone, weighting each fitting event equally."""
    if not cases:
        raise ValueError("No fitting events")
    designs, targets = [], []
    for columns, target in cases:
        if columns.shape != (len(target), 2) or len(target) < 2:
            raise ValueError("Weighted forecasts and observed event lengths differ")
        scale = np.sqrt(len(target) - 1)
        designs.append(columns[1:] / scale)
        targets.append((target[1:] - target[0]) / scale)
    x, y = np.vstack(designs), np.concatenate(targets)
    coef = nnls(x, y)[0]
    norms = np.linalg.norm(x, axis=0)
    singles = [float(nnls(x[:, j : j + 1], y)[0][0]) for j in range(2)]
    return {
        "weighted_sum": coef.tolist(),
        "weighted_gated": [singles[0], 0.0],
        "weighted_additive": [0.0, singles[1]],
        "rank": int(np.linalg.matrix_rank(x)),
        "cosine": float((x[:, 0] / norms[0]) @ (x[:, 1] / norms[1]))
        if np.all(norms > 0)
        else None,
    }


def combine(
    gated: np.ndarray,
    additive: np.ndarray,
    no_meal_additive: np.ndarray,
    initial: float,
    weights: dict,
) -> dict:
    """Use each prescribed contrast without estimating weights on this event."""
    x = excursions(gated, additive, initial)
    return {
        "gated": gated,
        "additive": additive,
        "sum": initial + x.sum(axis=1),
        # G0 + (G-G0) + (A-A0) = G + (A-A0); G0 cancels algebraically.
        "meal_sum": gated + (additive - no_meal_additive),
        **{
            name: initial + x @ weights[name]
            for name in MODES
            if name.startswith("weighted_")
        },
    }


def measure(row: dict, insulin: np.ndarray, variance: dict) -> dict:
    """Measure only insulin; glucose timing is an observed reference for phase."""
    # Scoring routines accept three channels. Only the insulin scores are retained.
    # The observed glucose peak supplies the reference for the insulin phase.
    obs = np.asarray(row["targets"]["I"])
    score = trial.scores.measure(row, row["targets"] | {"I": insulin}, variance)
    t = np.asarray(row["time"])
    err = insulin - obs
    late = (t >= t[-1] - 60) & (t > t[0])
    pair = score["paired_peaks"]
    return {
        "insulin_nmse": score["target_nmse"]["I"],
        "insulin_mae": float(np.mean(abs(err[1:]))),
        "late_rmse": float(np.sqrt(np.mean(err[late] ** 2))),
        "end_error": float(err[-1]),
        "minimum_insulin": float(np.min(insulin)),
        "first_meal": score["first_meal"],
        "prominent_peaks": score.get("prominent_peaks"),
        "prominent_peaks_passed": score["all_prominent_peaks"],
        "all_insulin_features_passed": score["complete_with_peaks"],
        "peak_time_error": pair["insulin_error_min"],
        "insulin_peak_min": pair["forecast"]["I"]["time_min"]
        if pair["forecast"]
        else None,
        "observed_insulin_peak_min": pair["observed"]["I"]["time_min"]
        if pair["observed"]
        else None,
        "observed_glucose_peak_min": pair["observed"]["Gp"]["time_min"]
        if pair["observed"]
        else None,
        "lag_to_observed_glucose_min": pair["forecast"]["lag_min"]
        if pair["forecast"]
        else None,
        "peak_overshoot": score.get("peak_level_error"),
    }


def summarize(events: list[dict]) -> dict:
    """Report equal-event average errors and per-meal success counts."""
    meals = [e for e in events if e["first_meal"] is not None]

    def mean(values):
        return float(np.mean(values)) if values else None

    return {
        "event_count": len(events),
        "meal_count": len(meals),
        **{
            k: mean([e[k] for e in events])
            for k in ("insulin_nmse", "insulin_mae", "late_rmse")
        },
        "first_rise_mae": mean([e["first_meal"]["abs_error"] for e in meals]),
        "first_rise_passes": sum(e["first_meal"]["passed"] for e in meals),
        "peak_timing_passes": sum(
            e["peak_time_error"] is not None and abs(e["peak_time_error"]) <= 10
            for e in meals
        ),
        "prominent_peak_passes": sum(bool(e["prominent_peaks_passed"]) for e in meals),
        "all_insulin_features_passes": sum(
            bool(e["all_insulin_features_passed"]) for e in meals
        ),
        "first_rise_too_high": sum(
            e["first_meal"]["signed_error"] > e["first_meal"]["tolerance"]
            for e in meals
        ),
        "negative_insulin_events": sum(e["minimum_insulin"] < 0 for e in events),
    }


def plot(path: Path, curves: dict) -> None:
    """Overlay the prescribed sum and both sources on the original examples."""
    fig = Figure(figsize=(12, 6), constrained_layout=True)
    axes = fig.subplots(2, 3, sharex=True, sharey="col", squeeze=False)
    styles = {
        "observed": ("#151b29", "-"),
        "gated": ("#98633b", "--"),
        "additive": ("#098083", "-."),
        "sum": ("#7135a6", "-"),
    }
    for c, (eid, label) in enumerate(archived.EXAMPLES.items()):
        v = curves[eid]
        for r, family in enumerate(FAMILIES):
            ax = axes[r, c]
            for start, end in archived.meal_intervals(v["time"], v["meal"]):
                ax.axvspan(start, end, color="#e3e9d8", lw=0)
            for name, (color, style) in styles.items():
                y = v["observed"] if name == "observed" else v[family][name]
                ax.plot(v["time"], y, color=color, ls=style, lw=1.7)
            ax.grid(axis="y", alpha=0.18)
            if c == 0:
                ax.set_ylabel(f"{family.capitalize()} delay\nInsulin (pmol/L)")
            if r == 0:
                ax.set_title(label, loc="left")
            else:
                ax.set_xlabel("Minutes")
    fig.legend(
        [Line2D([], [], color=c, ls=s) for c, s in styles.values()],
        ["Observed", "Original", "Revised", "Sum of rises above initial insulin"],
        loc="outside upper center",
        ncols=4,
        frameon=False,
    )
    fig.savefig(path, dpi=150)


def run(source: Path, output: Path) -> dict:
    """Evaluate all campaign members under their original fitting/omission partition."""
    summary, plan, choices = (
        sealed_read(source / f"{n}.json") for n in ("summary", "plan", "choices")
    )
    rows = trial.primary.prior.base.load_rows()
    if (
        plan["protocol"] != "t2-additive-meal-drive-v1"
        or plan["training_sha256"] != content_sha256(rows)
        or plan["panels"] != trial.primary.prior.panels(set(rows))
        or not choices["plan"] == summary["plan"] == plan["artifact_sha256"]
        or choices["artifact_sha256"] != summary["choices"]
    ):
        raise ValueError("Changed source campaign or training cohort")
    stored = archived._curves(source, summary)
    classes = {"meal_only": [], "fasting": [], "infusion": [], "single_30g": []}
    weights, events, examples = {}, {}, {}
    for fold, panel in plan["panels"].items():
        decision = sealed_read(source / "decisions" / f"{fold}.json")
        if decision["artifact_sha256"] != choices["decisions"][fold]:
            raise ValueError("Changed source fit decision")
        weights[fold] = {}
        for family in FAMILIES:
            models = {}
            for mode in ("gated", "additive"):
                arm = family + "_" + mode
                endpoint = sealed_read(source / "fits" / fold / f"{arm}.json")
                models[mode] = endpoint["value"]
                if (
                    endpoint["artifact_sha256"] != decision["endpoints"][arm]
                    or sorted(models[mode]["fit_ids"]) != panel["fit_ids"]
                ):
                    raise ValueError("Changed archived fit or training membership")
            fitting = []
            for i in panel["fit_ids"]:
                r = rows[i]
                obs = np.asarray(r["targets"]["I"])
                p = [
                    trial.fit_engine.predict(
                        model, trial.primary.prior.seq.forecast_inputs(r)
                    )["I"]
                    for model in models.values()
                ]
                fitting.append((excursions(*p, obs[0]), obs))
            gains = calibrate(fitting)
            weights[fold][family] = gains | {"fit_ids": panel["fit_ids"]}
            for i in panel["assessment_ids"]:
                r, c = rows[i], stored[i]
                obs = np.asarray(r["targets"]["I"])
                if c["fold"] != fold or i in panel["fit_ids"]:
                    raise ValueError("An omitted trajectory entered weight fitting")
                ys = []
                for mode, model in models.items():
                    y = trial.fit_engine.predict(
                        model, trial.primary.prior.seq.forecast_inputs(r)
                    )["I"]
                    np.testing.assert_allclose(
                        y,
                        c["predictions"][family + "_" + mode]["I"],
                        atol=1e-9,
                        rtol=1e-11,
                    )
                    ys.append(y)
                meal = np.asarray(r["inputs"][trial.scores.MEAL])
                suppressed = r | {
                    "inputs": r["inputs"] | {trial.scores.MEAL: np.zeros_like(meal)}
                }
                no_meal = trial.fit_engine.predict(
                    models["additive"],
                    trial.primary.prior.seq.forecast_inputs(suppressed),
                )["I"]
                predictions = combine(*ys, no_meal, obs[0], gains)
                event = events.setdefault(i, {})
                event[family] = {
                    name: measure(r, y, decision["variances"])
                    for name, y in predictions.items()
                }
                if family == FAMILIES[0]:
                    first = event[family]["gated"]["first_meal"]
                    infused = np.any(r["inputs"][trial.scores.INFUSION])
                    classes[
                        "infusion" if infused else ("meal_only" if first else "fasting")
                    ].append(i)
                    if (
                        not infused
                        and first
                        and c["metrics"][family + "_gated"]["meal_count"] == 1
                        and np.isclose(first["dose_g"], 30)
                    ):
                        classes["single_30g"].append(i)
                if i in archived.EXAMPLES:
                    examples.setdefault(
                        i, {"time": r["time"], "meal": meal, "observed": obs}
                    )[family] = predictions
    groups = {
        g: {
            f: {m: summarize([events[i][f][m] for i in ids]) for m in MODES}
            for f in FAMILIES
        }
        for g, ids in classes.items()
    }
    if set(events) != set(rows):
        raise ValueError("One forecast is missing")
    result = sealed_write(
        output / "summary.json",
        {
            "protocol": "t2-insulin-superposition-v1",
            "source": summary["artifact_sha256"],
            "definitions": {
                "sum": (
                    "I_gated + (I_additive - I(0)). Both forecasts start at the "
                    "same observed insulin."
                ),
                "meal_sum": (
                    "I_gated + (I_additive - I_additive_no_meal). Set only meal rate "
                    "to zero with auxiliaries, infusion and initials fixed. This "
                    "keeps one gated background and both models' meal increments."
                ),
                "weighted": (
                    "I(0) plus one or both excursion columns with constant "
                    "nonnegative weights estimated on the eight fitting events. "
                    "Freeze the weights for all omitted events in each fold."
                ),
                "scope": (
                    "Insulin-only output diagnostic. Phase uses the observed glucose "
                    "peak as reference. These curve combinations only forecast insulin."
                ),
            },
            "official_validation_accessed": False,
            "test_accessed": False,
            "weights": weights,
            "groups": groups,
            "group_ids": classes,
            "events": events,
        },
    )
    plot(output / "insulin-sums.png", examples)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=trial.DEFAULT)
    p.add_argument("--output", type=Path, default=DEFAULT)
    args = p.parse_args()
    print(run(args.source, args.output)["artifact_sha256"])
