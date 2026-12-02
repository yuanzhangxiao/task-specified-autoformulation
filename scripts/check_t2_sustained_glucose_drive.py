"""Replay the compact glucose-recruitment experiment and isolate each added term."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_additive_meal_drive as previous
from scripts import run_t2_sustained_glucose_drive as trial
from scripts import t2_sustained_glucose_drive as fits
from scripts.check_t2_paired_peak_delays import verdict


def basal_term_effects(model: dict, row: dict, variances: dict, recorded: dict) -> dict:
    """Disable basal meal and glucose stimulation individually at the joint fit."""
    if model["drive"] != "combined" or row["trajectory_id"] in model["fit_ids"]:
        raise ValueError("Require the joint endpoint and an omitted event")
    inputs = previous.primary.prior.seq.forecast_inputs(row)
    all_terms = fits.predict(model, inputs)
    for name in variances:
        np.testing.assert_allclose(
            all_terms[name], recorded[name], atol=1e-9, rtol=1e-11
        )
    result = {}
    for label, mode in (
        ("both", "combined"),
        ("without_meal_term", "glucose"),
        ("without_glucose_term", "additive"),
        ("without_either", "gated"),
    ):
        partial = (
            all_terms
            if mode == "combined"
            else fits.predict(model | {"drive": mode}, inputs)
        )
        np.testing.assert_array_equal(partial["Gp"], all_terms["Gp"])
        delta = all_terms["I"] - partial["I"]
        if np.min(delta) < -1e-8:
            raise ValueError("Removing a nonnegative drive increased insulin")
        score = previous.scores.measure(row, partial, variances)
        window = score["first_meal"]
        values = None
        if window:
            lo, hi = window["onset"], window["end"]
            sample = np.linspace(lo, hi, 5)
            values = np.interp(sample, row["time"], delta).tolist()
        result[label] = {
            "insulin_nmse": score["target_nmse"]["I"],
            "insulin_max_effect": float(np.max(delta)),
            "insulin_effect_at_window_quarters": values,
            "rise": window["predicted_rise"] if window else None,
            "insulin_peaks_min": score["prominent_peaks"]["forecast"]
            if window
            else None,
        }
    return result


def _features(metric: dict) -> dict:
    """Compare the original discrete criteria and the added first-window checks."""
    first, fast = metric["first_meal"], metric["fasting"]
    phase = metric["first_profile"]
    return (
        verdict(metric)
        | {
            k: phase[k] if phase else None
            for k in (
                "early_passed",
                "late_passed",
                "phases_passed",
                "amplitude_and_peak_time_passed",
            )
        }
        | {
            "rise": first["passed"] if first else None,
            "fasting": fast["last_hour_insulin_rmse"]
            <= previous.scores.FASTING_RMSE_LIMIT
            if fast
            else None,
        }
    )


def run(root: Path) -> dict:
    """Re-integrate the frozen fits for every omitted public training schedule."""
    summary, plan, choices = (
        sealed_read(root / f"{key}.json") for key in ("summary", "plan", "choices")
    )
    rows = previous.primary.prior.base.load_rows()
    if (
        summary["choices"] != choices["artifact_sha256"]
        or not summary["plan"] == choices["plan"] == plan["artifact_sha256"]
        or content_sha256(rows) != plan["training_sha256"]
        or previous.primary.prior.panels(set(rows)) != plan["panels"]
    ):
        raise ValueError("Training events or frozen comparison differ")
    effects, grids = {}, {}
    for fold, split in plan["panels"].items():
        d = sealed_read(root / "decisions" / f"{fold}.json")
        if d["artifact_sha256"] != choices["decisions"][fold]:
            raise ValueError("Fold decision differs")
        for family in fits.FAMILIES:
            for drive in fits.DRIVES:
                arm = f"{family}_{drive}"
                stored = sealed_read(root / "fits" / fold / f"{arm}.json")
                model = stored["value"]
                if (
                    stored["artifact_sha256"] != d["endpoints"][arm]
                    or sorted(model["fit_ids"]) != split["fit_ids"]
                ):
                    raise ValueError("Model receipt differs")
                for event in split["assessment_ids"]:
                    rec = sealed_read(root / "curves/omitted" / f"{event}.json")
                    if rec["inputs"] != {
                        "choices": choices["artifact_sha256"],
                        "fold": fold,
                        "event": event,
                    }:
                        raise ValueError("Prediction is from a different fold")
                    row = rows[event]
                    inputs = previous.primary.prior.seq.forecast_inputs(row)
                    fitted = rec["value"]["predictions"][arm]
                    y = fits.predict(model, inputs)
                    for k in y:
                        np.testing.assert_allclose(
                            y[k], fitted[k], rtol=1e-11, atol=1e-9
                        )
                    fine = fits.predict(
                        model, inputs, substeps=4 * model["reference"]["substeps"]
                    )
                    a, b = (
                        _features(trial.scores.measure(row, p, d["variances"]))
                        for p in (y, fine)
                    )
                    grids.setdefault(arm, {})[event] = {
                        "changed_checks": [k for k in a if a[k] != b[k]],
                        "max_difference": {
                            k: float(np.max(abs(y[k] - fine[k]))) for k in y
                        },
                    }
                    if drive == "combined":
                        effects.setdefault(family, {})[event] = basal_term_effects(
                            model, row, d["variances"], fitted
                        )
    return sealed_write(
        root / "terms-and-grid.json",
        {
            "summary": summary["artifact_sha256"],
            "conditional_effects": effects,
            "grid": grids,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    print(run(parser.parse_args().root)["artifact_sha256"])
