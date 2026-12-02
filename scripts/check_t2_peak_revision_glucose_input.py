"""Condition the fitted insulin equation on recorded glucose in a post-fit audit."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_peak_revision as trial
from scripts import t2_meal_shape_audit as shapes
from scripts import t2_paired_peak_scores as timing

EVENTS = ("train_001", "train_009", "train_010")
MODES = ("control", "routed")


def conditional_insulin(ep: dict, forcing, gp: np.ndarray) -> np.ndarray:
    """Solve the insulin and meal states on the native grid for a supplied Gp."""
    f, p, ref = forcing, ep["parameters"], ep["reference"]
    family, mode = ep["family"], ep["mode"]
    if (
        family not in trial.engine.FAMILIES
        or mode not in MODES
        or ep.get("drive") != "combined"
    ):
        raise ValueError("Unsupported diagnostic endpoint")
    if (
        gp.shape != f.meal.shape
        or not np.isfinite(gp).all()
        or np.any(gp < 0)
        or not np.allclose(gp[:, 0], f.g0, rtol=1e-12, atol=1e-10)
    ):
        raise ValueError(
            "Require native-grid nonnegative Gp matching its known initial"
        )
    lag = trial.engine.base.ode._lag
    zero = np.zeros_like(f.g0)
    meal = lag(f.meal, zero, np.exp(p["log_tau_meal"]), f.dt)
    if family == "absorption":
        meal = lag(meal, zero, np.exp(p["log_tau_delay"]), f.dt)
    gm, gs = ref["normalizers"]["Gp"]
    im, ins = ref["normalizers"]["I"]
    z = (gp - gm) / gs
    j = p["i_meal"] * meal
    threshold = f.g0 if mode == "control" else np.maximum(ref["fasting_glucose"], f.g0)
    k = p["i_glucose"] * np.maximum(0, (gp - threshold[:, None]) / gs)
    stimulus = j + p["i_glucose"] * z
    if family == "secretion":
        tau = np.exp(p["log_tau_delay"])
        if mode == "routed":
            k = lag(k, zero, tau, f.dt)
            stimulus = j + p["i_glucose"] * z[:, :1] + k
        else:
            stimulus = lag(stimulus, p["i_glucose"] * z[:, 0], tau, f.dt)
    h = im + ins * (
        p["i_offset"] + p["i_egp"] * f.egp + p["i_infusion"] * f.infusion + stimulus
    )
    basal = ref["basal_level"] * np.exp(
        -np.maximum((ref["fasting_glucose"] - gp) / gs, 0)
    )
    return lag(
        np.maximum(basal + ins * (j + k), h), f.i0, np.exp(p["log_tau_insulin"]), f.dt
    )


def features(t: np.ndarray, meal, gp: np.ndarray, insulin: np.ndarray) -> dict:
    """Evaluate whole-event list, dominant pair and first-window rise and time."""
    scores = trial.engine.prior.scores
    w = scores.first_meal_window(t, meal)
    if w is None:
        raise ValueError("Expected a meal schedule")
    onset, end = w["onset"], w["end"]
    pair = timing.peak_pair(t, {"Gp": gp, "I": insulin}, int(np.searchsorted(t, onset)))
    return {
        "gp_peak_min": pair["Gp"]["time_min"],
        "insulin_peak_min": pair["I"]["time_min"],
        "lag_min": pair["lag_min"],
        "peak_times_min": shapes.peaks(t, insulin, onset),
        "first_rise": scores._rise(t, insulin, onset, end),
        "first_peak_min": trial.scores._peak(t, insulin, onset, end)["earliest"],
    }


def replay(ep: dict, row: dict) -> dict:
    """Reproduce the complete model, then replace only its glucose signal."""
    if row["trajectory_id"] in ep["fit_ids"] or not row["trajectory_id"].startswith(
        "train_"
    ):
        raise ValueError("A separate public training event is required")
    ref = ep["reference"]
    row_inputs = trial.primary.prior.seq.forecast_inputs(row)
    forcing = trial.engine.base._forcing(ref, [row_inputs], ref["substeps"])
    native = trial.engine._curves(
        ep["family"], ep["mode"], ep["parameters"], ref, replace(forcing, substeps=1)
    )[0]
    simulator = conditional_insulin(ep, forcing, native[None, :, 0])[0]
    np.testing.assert_allclose(simulator, native[:, 1], rtol=2e-12, atol=1e-10)
    t = np.asarray(row["time"], dtype=float)
    measured_gp = trial.engine.base.ode._vector(row, "targets", "Gp")
    measured_i = trial.engine.base.ode._vector(row, "targets", "I")
    dense_t = np.linspace(t[0], t[-1], native.shape[0])
    conditional = conditional_insulin(
        ep, forcing, np.interp(dense_t, t, measured_gp)[None]
    )[0]
    n = forcing.substeps
    triplet = {
        "observed": (measured_gp, measured_i),
        "simulated_glucose": (native[::n, 0], simulator[::n]),
        "observed_glucose": (measured_gp, conditional[::n]),
    }
    vals = {}
    for key, (gp, insulin) in triplet.items():
        vals[key] = features(t, row["inputs"][trial.engine.base.ode.MEAL], gp, insulin)
        vals[key]["insulin_rmse"] = float(
            np.sqrt(np.mean((insulin[1:] - measured_i[1:]) ** 2))
        )
    return {
        "features": vals,
        "native_grid_max_round_trip_error": float(
            np.max(abs(simulator - native[:, 1]))
        ),
    }


def run(root: Path) -> dict:
    """Inspect the selected schedules only after verifying every selection lock."""
    summary, plan, choices = (
        sealed_read(root / f"{s}.json") for s in ("summary", "plan", "choices")
    )
    rows = trial.primary.prior.base.load_rows()
    if (
        plan["protocol"] != "t2-meal-peak-revision-v1"
        or summary["choices"] != choices["artifact_sha256"]
        or not choices["plan"] == plan["artifact_sha256"] == summary["plan"]
        or content_sha256(rows) != plan["training_sha256"]
    ):
        raise ValueError("Changed training experiment")
    cases = {"selection": {}, "assessment": {}}
    for fold, split in plan["panels"].items():
        locked = sealed_read(root / "decisions" / f"{fold}.json")
        if (
            locked["artifact_sha256"] != choices["decisions"][fold]
            or locked["plan"] != choices["plan"]
            or any(locked[k] != v for k, v in split.items())
        ):
            raise ValueError("Changed roles or decisions")
        for role in cases:
            for event in set(EVENTS).intersection(split[f"{role}_ids"]):
                if event in cases[role]:
                    raise ValueError("Duplicate event")
                out = {}
                for family in trial.engine.FAMILIES:
                    for mode in MODES:
                        arm = f"{family}_{mode}"
                        rec = sealed_read(root / "fits" / fold / f"{arm}.json")
                        ep = rec["value"]
                        if (
                            rec["artifact_sha256"] != locked["endpoints"][arm]
                            or sorted(ep["fit_ids"]) != split["fit_ids"]
                            or (ep["mode"], ep["family"]) != (mode, family)
                        ):
                            raise ValueError("Changed model")
                        out[arm] = replay(ep, rows[event])
                cases[role][event] = {"fold": fold, "arms": out}
    if any(set(records) != set(EVENTS) for records in cases.values()):
        raise ValueError("Missing registered diagnostic event")
    return sealed_write(
        root / "conditional.json",
        {
            "protocol": "t2-conditional-glucose-1",
            "summary": summary["artifact_sha256"],
            "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "events": cases,
            "selection_changed": False,
            "parameters_refitted": False,
            "uses_target_at_future_times": True,
            "use": "Observed-glucose input to the fitted insulin equation.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    print(run(parser.parse_args().root)["artifact_sha256"])
