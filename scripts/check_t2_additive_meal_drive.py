"""Isolate the equation edit at frozen coefficients and check integration accuracy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_additive_meal_drive as trial
from scripts import run_t2_peak_order_continuation as previous
from scripts import t2_additive_meal_drive as fits
from scripts import t2_first_meal_scores as scores
from scripts.check_t2_paired_peak_delays import verdict


def equation_effect(model: dict, row: dict, variances: dict) -> dict:
    """Change only the insulin drive on an event outside the original fitting set."""
    if row["trajectory_id"] in model["fit_ids"]:
        raise ValueError("The equation audit requires a separate training event")
    given = previous.primary.prior.seq.forecast_inputs(row)
    curves = {d: fits.predict(model | {"drive": d}, given) for d in fits.DRIVES}
    before, after = curves["gated"], curves["additive"]
    for key, original in previous.primary.fits.predict(model, given).items():
        np.testing.assert_allclose(before[key], original, rtol=1e-12, atol=1e-10)
    np.testing.assert_array_equal(before["Gp"], after["Gp"])
    delta = after["I"] - before["I"]
    if np.min(delta) < -1e-8:
        raise ValueError("Adding nonnegative meal stimulation lowered insulin")
    if not np.any(row["inputs"][scores.MEAL]):
        for name in before:
            np.testing.assert_array_equal(after[name], before[name])
    return {
        "first_meal": {
            d: scores.measure(row, pred, variances)["first_meal"]
            for d, pred in curves.items()
        },
        "max_insulin_increase": float(np.max(delta)),
    }


def grid_check(model: dict, row: dict, stored: dict, variances: dict) -> dict:
    """Verify the saved predictions, then rescore on a fourfold finer solver grid."""
    if row["trajectory_id"] in model["fit_ids"]:
        raise ValueError("The grid check requires an omitted event")
    given = previous.primary.prior.seq.forecast_inputs(row)
    steps = model["reference"]["substeps"]
    base = fits.predict(model, given)
    for name, y in base.items():
        np.testing.assert_allclose(y, stored[name], rtol=1e-11, atol=1e-9)
    fine = fits.predict(model, given, substeps=4 * steps)
    metrics = [scores.measure(row, p, variances) for p in (base, fine)]
    meal_effect = None
    if model["drive"] == "additive" and metrics[0]["first_meal"] is not None:
        # Keep the refitted glucose/insulin trajectories' coefficients fixed.
        gated = fits.predict(model | {"drive": "gated"}, given)
        sc = scores.measure(row, gated, variances)
        meal_effect = {
            "rise_with_term": metrics[0]["first_meal"]["predicted_rise"],
            "rise_without_term": sc["first_meal"]["predicted_rise"],
            "peak_times_without_term_min": sc["prominent_peaks"]["forecast"],
        }
    flags = [
        verdict(m)
        | {
            "first_meal_rise": m["first_meal"]["passed"] if m["first_meal"] else None,
            "fasting_recovery": m["fasting"]["last_hour_insulin_rmse"]
            <= scores.FASTING_RMSE_LIMIT
            if m["fasting"]
            else None,
        }
        for m in metrics
    ]
    return {
        "substeps_per_observation": [steps, 4 * steps],
        "changed_checks": [k for k, v in flags[0].items() if flags[1][k] != v],
        "basal_meal_term_at_refitted_coefficients": meal_effect,
        "peak_times_min": [
            m["prominent_peaks"]["forecast"] if m["meal_count"] else [] for m in metrics
        ],
        "max_grid_difference": {k: float(np.max(abs(base[k] - fine[k]))) for k in base},
    }


def run(root: Path, previous_root: Path) -> dict:
    """Replay omitted forecasts and isolate the edit at the previous coefficients."""
    rows = trial.primary.prior.base.load_rows()
    results, plan, choices = (
        sealed_read(root / f"{n}.json") for n in ("summary", "plan", "choices")
    )
    old_plan, old_lock = (
        sealed_read(previous_root / f"{n}.json") for n in ("plan", "choices")
    )
    if (
        results["choices"] != choices["artifact_sha256"]
        or not results["plan"] == choices["plan"] == plan["artifact_sha256"]
        or old_lock["plan"] != old_plan["artifact_sha256"]
        or not old_plan["training_sha256"]
        == plan["training_sha256"]
        == content_sha256(rows)
        or old_plan["primary_plan"] != plan["primary_plan"]
        or not old_plan["panels"]
        == plan["panels"]
        == trial.primary.prior.panels(set(rows))
    ):
        raise ValueError("Source campaigns or training events differ")
    fixed, grids = {}, {}
    for fold, split in plan["panels"].items():
        decision = sealed_read(root / "decisions" / f"{fold}.json")
        old = sealed_read(previous_root / "decisions" / f"{fold}.json")
        if (
            decision["artifact_sha256"] != choices["decisions"][fold]
            or old["artifact_sha256"] != old_lock["decisions"][fold]
        ):
            raise ValueError("Changed fold decision")
        variances = decision["variances"]
        for family in fits.FAMILIES:
            prior = sealed_read(
                previous_root / "fits" / fold / "peak_order" / f"{family}.json"
            )
            if (
                prior["artifact_sha256"] != old["endpoints"]["peak_order"][family]
                or sorted(prior["value"]["fit_ids"]) != split["fit_ids"]
            ):
                raise ValueError("Changed archived coefficients")
            fixed.setdefault(fold, {})[family] = {
                i: equation_effect(prior["value"], rows[i], variances)
                for i in split["selection_ids"] + split["assessment_ids"]
            }
            for drive in fits.DRIVES:
                arm = f"{family}_{drive}"
                holder = sealed_read(root / "fits" / fold / f"{arm}.json")
                if (
                    holder["artifact_sha256"] != decision["endpoints"][arm]
                    or sorted(holder["value"]["fit_ids"]) != split["fit_ids"]
                ):
                    raise ValueError("Changed comparison endpoint")
                for i in split["assessment_ids"]:
                    rec = sealed_read(root / "curves" / "omitted" / f"{i}.json")
                    if rec["inputs"] != {
                        "choices": choices["artifact_sha256"],
                        "fold": fold,
                        "event": i,
                    }:
                        raise ValueError(
                            "Stored prediction belongs to a different fold"
                        )
                    grids.setdefault(arm, {})[i] = grid_check(
                        holder["value"],
                        rows[i],
                        rec["value"]["predictions"][arm],
                        variances,
                    )
    return sealed_write(
        root / "drive-audit.json",
        {
            "summary": results["artifact_sha256"],
            "archived_peak_order_choices": old_lock["artifact_sha256"],
            "edit_at_archived_coefficients": fixed,
            "integration_grid": grids,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=trial.DEFAULT)
    parser.add_argument("--previous", type=Path, default=previous.DEFAULT)
    args = parser.parse_args()
    print(run(args.source, args.previous)["artifact_sha256"])
