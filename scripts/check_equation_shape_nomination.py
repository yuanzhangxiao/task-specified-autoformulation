"""Test conditional shape nomination on synthetic forced ODEs with a hidden state."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import lfilter

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import equation_shape_nomination as screen
from scripts import run_t2_meal_history_revision as records
from scripts import t2_shape_nomination as grid

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-saturating-meal-v1"
LAWS = ("linear", "saturate_first", "saturate_second", "aliased_first")
KEYS = ("saturate_first", "saturate_second")
FEATURES = 96
FITTING = 8
HELD = 4
SEEDS = 12
CURVATURE = 0.75
NOISE = 0.04


def filtered(drive: np.ndarray) -> np.ndarray:
    """Sample y after each constant-input interval; z and y start at zero.

    4 dz/dt = drive - z, 9 dy/dt = z - y. The exact 1-unit update for y
    uses the previous z and the interval's drive. Only y is observed.
    """
    rz, ry = np.exp(-1 / 4.0), np.exp(-1 / 9.0)
    c = (4.0 / (4.0 - 9.0)) * (rz - ry)
    z = lfilter([1 - rz], [1, -rz], drive, axis=-1)
    z0 = np.zeros_like(z)
    z0[..., 1:] = z[..., :-1]
    return lfilter([1.0], [1, -ry], c * z0 + (1 - ry - c) * drive, axis=-1)


def cohort(law: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate event-specific nonnegative inputs and noisy observed response."""
    if law not in LAWS or seed < 0:
        raise ValueError("Require a registered law and nonnegative seed")
    rng = np.random.default_rng(
        np.random.SeedSequence([20261202, LAWS.index(law), seed])
    )
    x = np.zeros((2, FITTING + HELD, FEATURES))
    for driver in x:
        for event in driver:
            scale = np.exp(rng.uniform(np.log(0.5), np.log(1.8)))
            for _ in range(rng.integers(2, 5)):
                begin = rng.integers(0, 77)
                length = rng.integers(4, 17)
                event[begin : begin + length] += scale * rng.uniform(0.2, 3.2)
    if law == "aliased_first":
        x[1] = x[0]
    terms = 2.0 * x
    if law != "linear":
        j = int(law == "saturate_second")
        terms[j] /= 1.0 + CURVATURE * x[j]
    obs = filtered(terms.sum(axis=0))
    return x, obs + rng.normal(0, NOISE, size=obs.shape)


def linear_gains(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit two nonnegative gains with a minimum-norm solution for exact aliases."""
    design = filtered(x).reshape(2, -1).T
    if np.array_equal(design[:, 0], design[:, 1]):
        v = design[:, 0]
        gain = np.clip((v @ y.ravel()) / (2 * (v @ v)), 0, 8)
        return np.array([gain, gain])
    fit = lsq_linear(design, y.ravel(), bounds=(0, 8))
    if not fit.success:
        raise ValueError(f"Linear parent solver failed: {fit.message}")
    return fit.x


def profiles(x: np.ndarray, y: np.ndarray, parent: np.ndarray) -> dict:
    """Score every one-term modification of the frozen, jointly fitted parent."""
    linear = filtered(x)
    out = {}
    for j, key in enumerate(KEYS):
        gains = grid._gains(parent[j], 0.0, 8.0)
        fixed = parent[1 - j] * linear[1 - j]
        values = []
        for curvature in grid.CURVATURES:
            term = filtered(x[j] / (1 + curvature * x[j]))
            err = fixed + gains[:, None, None] * term - y
            values.append((err**2).mean(axis=-1))
        out[key] = screen.TermProfile(
            grid.CURVATURES, gains, np.array(values), parent[j]
        )
    return out


def trial(law: str, seed: int) -> dict:
    """Lock a choice on eight events, then forecast four separately drawn events."""
    x, y = cohort(law, seed)
    fit, held = x[:, :FITTING], x[:, FITTING:]
    parent = linear_gains(fit, y[:FITTING])
    terms = profiles(fit, y[:FITTING], parent)
    ids = [f"fit_{j}" for j in range(FITTING)]
    result = screen.nominate(ids, terms)
    chosen = result["decision"]
    controls = np.einsum("d,det->et", parent, filtered(held))
    pred = controls
    gain = curvature = None
    if chosen in KEYS:
        j = KEYS.index(chosen)
        p = terms[chosen]
        ib, ia = np.unravel_index(np.argmin(p.losses.mean(axis=-1)), p.losses.shape[:2])
        gain, curvature = float(p.gains[ia]), float(p.shapes[ib])
        pred = parent[1 - j] * filtered(held[1 - j]) + gain * filtered(
            held[j] / (1 + curvature * held[j])
        )
    control_mse, selected_mse = [
        float(np.mean((v - y[FITTING:]) ** 2)) for v in (controls, pred)
    ]
    return {
        "law": law,
        "seed": seed,
        "parent_gains": parent.tolist(),
        "decision": chosen,
        "supported_edits": result["supported_edits"],
        "tied_best_edits": result["tied_best_edits"],
        "selected_gain": gain,
        "selected_curvature": curvature,
        "held_parent_mse": control_mse,
        "held_selected_mse": selected_mse,
    }


def run(root: Path) -> dict:
    """Checkpoint 48 independent law/seed trials using the fixed nomination rule."""
    code = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(screen.__file__), Path(grid.__file__))
    }
    plan = sealed_write(
        root / "synthetic-cases/plan.json",
        {
            "protocol": "synthetic-two-driver-shape-nomination-v1",
            "laws": list(LAWS),
            "seeds": list(range(SEEDS)),
            "fit_events": FITTING,
            "held_events": HELD,
            "points_per_event": FEATURES,
            "known_lag_constants": [4, 9],
            "true_gains": [2, 2],
            "true_nonlinear_curvature": CURVATURE,
            "noise_sd": NOISE,
            "curvature_grid": grid.CURVATURES.tolist(),
            "screen_protocol": screen.PROTOCOL,
            "code": code,
        },
    )
    cases = []
    for law in LAWS:
        for seed in range(SEEDS):
            cases.append(
                records.cached(
                    root / "synthetic-cases" / f"{law}-{seed}.json",
                    {"plan": plan["artifact_sha256"], "law": law, "seed": seed},
                    lambda law=law, seed=seed: trial(law, seed),
                )["value"]
            )
    summary = {}
    for law in LAWS:
        group = [c for c in cases if c["law"] == law]
        summary[law] = {
            "decisions": dict(Counter(c["decision"] for c in group)),
            "ties_both": sum(len(c["tied_best_edits"]) == 2 for c in group),
            "mean_held_parent_mse": float(
                np.mean([c["held_parent_mse"] for c in group])
            ),
            "mean_held_selected_mse": float(
                np.mean([c["held_selected_mse"] for c in group])
            ),
        }
    return sealed_write(
        root / "synthetic.json",
        {
            "plan": plan["artifact_sha256"],
            "summary": summary,
            "cases": cases,
            "scope": (
                "Two registered nonlinear alternatives and the linear parent. "
                "Known lag constants and state structure. We observe the output. "
                "The parent used all eight fitting events. Four fresh events give the "
                "final MSE. Identical drivers leave the nonlinear term ambiguous."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    result = run(parser.parse_args().root)
    print(result["summary"])
