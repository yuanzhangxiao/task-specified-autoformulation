"""Replay the fitted delay hypotheses at finer resolution and with the lag bypassed."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_paired_peak_delays as trial


def verdict(event: dict) -> dict:
    """Keep the individual feature outcomes so a compensating gate flip is visible."""
    pair = event["paired_peaks"]
    return event["checks"] | {
        "all_prominent_peaks": event["all_prominent_peaks"],
        "paired_timing": pair["all_within_10"],
        "all_checks_and_timing": pair["all_checks_and_timing"],
    }


def replay(model: dict, row: dict, original: dict, variances: dict) -> tuple:
    """Measure the contribution of the added delay and each public mechanism."""
    family = model["family"]
    if family not in trial.HYPOTHESES or row["trajectory_id"] in model["fit_ids"]:
        raise ValueError("Expected a frozen delay hypothesis and an omitted event")
    steps = model["reference"]["substeps"]
    inputs = trial.prior.seq.forecast_inputs(row)
    predict = trial.fits.predict
    nominal = predict(model, inputs)
    refined = predict(model, inputs, substeps=4 * steps)
    instant = predict(model, inputs, bypass_delay=True)
    without_meal = inputs | {
        "inputs": inputs["inputs"]
        | {trial.prior.base.MEAL: np.zeros(len(row["time"])).tolist()}
    }
    no_meal = predict(model, without_meal)
    no_action = predict(
        model | {"parameters": model["parameters"] | {"d_action": 0}}, inputs
    )
    for name, y in nominal.items():
        np.testing.assert_allclose(y, original[name], rtol=1e-11, atol=1e-9)
    if family == "secretion":
        np.testing.assert_array_equal(nominal["Gp"], instant["Gp"])
    events = {
        name: trial.scores.measure(row, curves, variances)
        for name, curves in (
            ("fitted", nominal),
            ("finer_grid", refined),
            ("instantaneous", instant),
        )
    }
    old, fine = events["fitted"], events["finer_grid"]
    old_verdict, fine_verdict = verdict(old), verdict(fine)
    return events, {
        "dt_minutes": float((row["time"][1] - row["time"][0]) / steps),
        "delay_minutes": float(np.exp(model["parameters"]["log_tau_delay"])),
        "grid_changed_features": sorted(
            k
            for k, v in old_verdict.items()
            if v != fine_verdict[k]
        ),
        "prominent_peaks_minutes": {
            label: event["prominent_peaks"]["forecast"] if event["meal_count"] else []
            for label, event in (("fitted", old), ("finer_grid", fine))
        },
        "max_grid_difference": {
            n: float(np.max(abs(y - refined[n]))) for n, y in nominal.items()
        },
        "max_delay_effect": {
            n: float(np.max(abs(y - instant[n]))) for n, y in nominal.items()
        },
        "max_meal_effect_on_Gp_with_auxiliaries_fixed": float(
            np.max(abs(nominal["Gp"] - no_meal["Gp"]))
        ),
        "max_delayed_insulin_action_effect_on_U": float(
            np.max(abs(nominal["U"] - no_action["U"]))
        ),
    }


def run(root: Path, *, peak_order: bool = False) -> dict:
    """Inspect locked held-event predictions without changing a fit or a choice."""
    rows = trial.prior.base.load_rows()
    choices, summary, plan = (
        sealed_read(root / f"{name}.json") for name in ("choices", "summary", "plan")
    )
    if (
        content_sha256(rows) != plan["training_sha256"]
        or plan["panels"] != trial.prior.panels(set(rows))
        or not summary["plan"] == choices["plan"] == plan["artifact_sha256"]
        or summary["choices"] != choices["artifact_sha256"]
    ):
        raise ValueError("Training data, partitions or selection changed")
    expected_protocol = (
        "t2-peak-order-continuation-v1" if peak_order else "t2-paired-peak-delays-v1"
    )
    if plan["protocol"] != expected_protocol:
        raise ValueError("Source does not match the requested fit")
    variant = "peak_order" if peak_order else "omitted"
    events = {
        n: {"fitted": {}, "finer_grid": {}, "instantaneous": {}}
        for n in trial.HYPOTHESES
    }
    effects = {n: {} for n in trial.HYPOTHESES}
    for fold, ids in plan["panels"].items():
        decision = sealed_read(root / "decisions" / f"{fold}.json")
        if decision["artifact_sha256"] != choices["decisions"][fold]:
            raise ValueError("Fold decision changed")
        fit_dir = root / "fits" / fold
        endpoints = decision["endpoints"]
        if peak_order:
            fit_dir = fit_dir / variant
            endpoints = endpoints[variant]
        for n in trial.HYPOTHESES:
            fit = sealed_read(fit_dir / f"{n}.json")
            if (
                fit["artifact_sha256"] != endpoints[n]
                or sorted(fit["value"]["fit_ids"]) != ids["fit_ids"]
                or fit["value"]["family"] != n
            ):
                raise ValueError("Fold fit changed")
            for i in ids["assessment_ids"]:
                case = sealed_read(root / "curves" / variant / f"{i}.json")
                if case["inputs"] != {
                    "choices": choices["artifact_sha256"],
                    "fold": fold,
                    "event": i,
                }:
                    raise ValueError("Omitted forecast changed")
                scores, effects[n][i] = replay(
                    fit["value"],
                    rows[i],
                    case["value"]["predictions"][n],
                    decision["variances"],
                )
                for version, sc in scores.items():
                    events[n][version][i] = sc
    measures = {
        n: {m: trial.scores.summarize(rows, table) for m, table in variants.items()}
        for n, variants in events.items()
    }
    original = summary["omitted"][variant] if peak_order else summary["omitted"]
    for n, versions in measures.items():
        if versions["fitted"] != original[n]:
            raise ValueError("Original held-event metrics differ")
    return sealed_write(
        root / "delay-diagnostics.json",
        {
            "summary": summary["artifact_sha256"],
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "results": measures,
            "per_event_effects": effects,
            "interpretation": (
                "Bypassing a lag or disabling an individual drive keeps all fitted "
                "coefficients and supplied auxiliaries fixed. Differences describe use "
                "of a pathway by the fitted model. Fourfold solver refinement leaves "
                "the measurement times fixed."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=trial.DEFAULT)
    parser.add_argument("--peak-order", action="store_true")
    args = parser.parse_args()
    record = run(args.source, peak_order=args.peak_order)
    print(record["artifact_sha256"])
