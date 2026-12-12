"""Score whole training events omitted from a fixed-equation fit."""

from __future__ import annotations

import numpy as np

from autoformalism.research.equilibrium_revision import ordered_excursion
from scripts.run_t2_basal_equilibrium import fasting_metrics
from scripts.score_reference_refits import errors
from scripts.select_t2_undershoot_gain import summarize
from scripts.t2_meal_forecast_metrics import event_metrics
from scripts.t2_meal_revision_fits import INFUSION, MEAL
from scripts.validate_t2_insulin_undershoot import THRESHOLD, undershoot


def _insulin(curve: dict, row: dict, scales: dict, spec: dict) -> dict:
    """Measure dip detection, temporal order and peak timing independently."""
    time, rates = row["time"], row["inputs"]
    obs, pred = curve["observed"], curve["predicted"]
    level = spec["calibration"]["resting_insulin"]["basal_level"]
    variances = {k: s**2 for k, s in scales.items()}
    return (
        event_metrics(time, rates[MEAL], obs, pred, variances)
        | fasting_metrics(time, rates[MEAL], rates[INFUSION], obs["I"], pred["I"])
        | {
            "undershoot": undershoot(time, obs["I"], pred["I"], level),
            "sequence": ordered_excursion(time, obs["I"], pred["I"], level, THRESHOLD),
        }
    )


def aggregate(records: dict[str, dict]) -> dict:
    """Give each omitted event equal weight, retaining its own fitting scales."""
    if not records:
        raise ValueError("Require at least one scored event")
    rows = list(records.values())
    names = rows[0]["target_nmse"].keys()
    if any(r["target_nmse"].keys() != names for r in rows):
        raise ValueError("Target channels differ across events")
    result = {"count": len(rows), "nmse": float(np.mean([r["nmse"] for r in rows]))}
    for key in ("target_nmse", "observed_min_mae", "observed_max_mae"):
        result[key] = {n: float(np.mean([r[key][n] for r in rows])) for n in names}
    result["rmse"] = {
        n: float(np.sqrt(np.mean([r["rmse"][n] ** 2 for r in rows]))) for n in names
    }
    if "I" in names:
        insulin = summarize(records)
        insulin.pop("events")  # The event count is already stored separately.
        witnesses = [r["sequence"] for r in rows if r["sequence"]["observed_sequence"]]
        result.update(
            insulin,
            observed_sequences=len(witnesses),
            captured_sequences=sum(s["predicted_sequence"] for s in witnesses),
            sequences_by_observed_dip=sum(not s["missing_sequence"] for s in witnesses),
        )
    return result


def evaluate(curves: list[dict], held: list[dict], scales: dict, spec: dict) -> dict:
    """Compare forecasts with the first post-initial occurrence of each extremum."""
    index = {r["trajectory_id"]: r for r in held}
    if (
        len(index) != len(held)
        or any(not key.startswith("train_") for key in index)
        or index.keys() != {c["trajectory_id"] for c in curves}
        or len(curves) != len(held)
    ):
        raise ValueError("Expected one forecast per distinct omitted training event")
    if not scales or any(s <= 0 or not np.isfinite(s) for s in scales.values()):
        raise ValueError("Require positive finite fitting scales")
    records = {}
    for curve in curves:
        key = curve["trajectory_id"]
        row = index[key]
        obs, pred = curve["observed"], curve["predicted"]
        if (
            not np.array_equal(curve["time"], row["time"])
            or len(row["time"]) < 2
            or not (obs.keys() == pred.keys() == row["targets"].keys() == scales.keys())
        ):
            raise ValueError("Scored time grid or target channels differ")
        record = {"observed_min_mae": {}, "observed_max_mae": {}}
        for name in scales:
            y, p = np.asarray(obs[name]), np.asarray(pred[name])
            if (
                not np.array_equal(y, row["targets"][name])
                or y.shape != p.shape
                or y.shape != (len(row["time"]),)
                or not np.isfinite([y, p]).all()
            ):
                raise ValueError("Require aligned finite forecasts and observations")
            for label, locate in (("min", np.argmin), ("max", np.argmax)):
                j = 1 + int(locate(y[1:]))
                record[f"observed_{label}_mae"][name] = float(abs(p[j] - y[j]))
        score = errors([curve], scales)
        record["nmse"] = score["nmse"]
        record["rmse"] = score["rmse"]
        record["target_nmse"] = {
            n: mse / scales[n] ** 2 for n, mse in score["event_mse"][key].items()
        }
        if "I" in scales:
            record.update(_insulin(curve, row, scales, spec))
        records[key] = record
    return aggregate(records) | {"events": records}
