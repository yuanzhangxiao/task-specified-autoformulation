"""Fit causal meal-history revisions of the frozen T2 insulin and disposal model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts import run_t2_sequence_revision as sequence

FAMILIES = ("linear_memory", "history_interaction", "history_joint")
TAU = 20.0
BUDGET = 20
RIDGE = 0.0025
LAGS = (1, 2, 4, 6)
HISTORY_LAGS = (2, 4, 6)


def _saturate(x: np.ndarray) -> np.ndarray:
    return x / (1 + x)


def _filters(drive: np.ndarray, dt: float) -> list[np.ndarray]:
    """Propagate six zero-initial, stable first-order stages."""
    stages = []
    zero = np.zeros(drive.shape[0])
    for _ in range(6):
        drive = sequence.base.ode._lag(drive, zero, TAU, dt)
        stages.append(drive)
    return stages


def meal_basis(
    meal: np.ndarray, dt: float, family: str
) -> tuple[np.ndarray, np.ndarray]:
    """Use only the current meal rate and accumulated causal responses."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown meal-history family {family!r}")
    if (
        not np.isfinite(dt)
        or dt <= 0
        or meal.ndim != 2
        or min(meal.shape) < 1
        or not np.all(np.isfinite(meal))
        or np.any(meal < 0)
    ):
        raise ValueError("Require finite nonnegative meal rates on an increasing grid")
    stages = _filters(meal, dt)
    features = [stages[j - 1] for j in LAGS]
    if family != "linear_memory":
        history = _filters(meal * _saturate(stages[3]), dt)
        features.extend(history[j - 1] for j in HISTORY_LAGS)
        features.extend(stages[j] * _saturate(stages[j]) for j in (1, 3))
    gates = np.stack([_saturate(stages[j]) for j in (1, 5)], axis=-1)
    return np.stack(features, axis=-1), gates


@dataclass
class _System:
    """Known drives from the frozen parent and editable meal dynamics."""

    forcing: sequence.base.ode._Forcing
    insulin_normalizer: tuple[float, float]
    disposal_scale: float
    insulin_tau: float
    action_tau: float
    gp: np.ndarray
    drive: np.ndarray
    d_base: np.ndarray
    d_action: float
    basis: np.ndarray
    gates: np.ndarray
    joint: bool

    def responses(self, beta: np.ndarray, scales: np.ndarray, *, jac: bool = False):
        """Integrate the projected balances and, on demand, their sensitivities."""
        f = self.forcing
        mean_i, scale_i = self.insulin_normalizer
        n = self.basis.shape[-1]
        gain = beta[:n] / scales
        drive = self.drive + scale_i * np.einsum("etn,n->et", self.basis, gain)
        lag = sequence.base.ode._lag
        insulin = lag(np.maximum(0, drive), f.i0, self.insulin_tau, f.dt)
        action = lag(
            (insulin - mean_i) / scale_i,
            (f.i0 - mean_i) / scale_i,
            self.action_tau,
            f.dt,
        )
        factor = (
            np.exp(np.einsum("etn,n->et", self.gates, beta[n:])) if self.joint else 1.0
        )
        coupling = self.d_action * self.disposal_scale * factor
        disposal = self.d_base + coupling * action
        step = slice(None, None, f.substeps)
        result = {
            "Gp": self.gp[:, step],
            "I": insulin[:, step],
            "U": (f.uii + np.maximum(0, disposal))[:, step],
        }
        if not jac:
            return result

        # Discontinuities in the derivative at the clipping point use the
        # zero subgradient. For each column the causal integrator is linear.
        e, t, _ = self.basis.shape

        def zero_lag(series, tau):
            flat = series.transpose(0, 2, 1).reshape(-1, t)
            return (
                lag(flat, np.zeros(flat.shape[0]), tau, f.dt)
                .reshape(e, n, t)
                .transpose(0, 2, 1)
            )

        j_i = zero_lag(
            (drive > 0)[..., None] * self.basis * (scale_i / scales), self.insulin_tau
        )
        j_a = zero_lag(j_i / scale_i, self.action_tau)
        j_d = np.expand_dims(coupling, -1) * j_a
        if self.joint:
            j_d = np.concatenate(
                [j_d, (coupling * action)[..., None] * self.gates], axis=-1
            )
            j_i = np.concatenate([j_i, np.zeros_like(self.gates)], axis=-1)
        j_u = j_d * (disposal > 0)[..., None]
        return result, j_i[:, step], j_u[:, step]


def _system(endpoint: dict, rows: list[dict], family: str) -> _System:
    parent = endpoint["parent"]
    p, stats = parent["parameters"], parent["normalizers"]
    inputs = [sequence.forecast_inputs(r) for r in rows]
    ode = sequence.base.ode
    f = ode._forcing(inputs, stats, parent["substeps"])
    if parent["family"] != "glucose_suppression":
        raise ValueError("Require a frozen glucose-suppression parent")
    choice = endpoint["choice"]
    q = 0.0
    if choice is not None:
        revision = sequence.generic.Revision(**choice["revision"])
        if choice["target"] not in ("Gp", "I") or revision.kind != "pulse":
            raise ValueError("Unknown initial excitation")
        grid = inputs[0]["time"]
        time = np.linspace(grid[0], grid[-1], f.gt.shape[1])
        initials = [
            (r["inputs"] | r["targets"] | r["auxiliaries"])[revision.source][0]
            for r in inputs
        ]
        q = sequence.generic.pulse_drive(
            revision,
            time,
            initials,
            sequence.generic.Calibration(**endpoint["calibration"]),
            choice["gain"],
            choice["tau"],
        )
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    meal = ode._lag(f.meal, np.zeros_like(f.g0), np.exp(p["log_tau_meal"]), f.dt)
    g_drive = gm + gs * (
        p["g_offset"] + p["g_tissue"] * f.gt + p["g_egp"] * f.egp + p["g_meal"] * meal
    )
    gp = ode._lag(
        np.maximum(0, g_drive) + (q if choice and choice["target"] == "Gp" else 0),
        f.g0,
        np.exp(p["log_tau_glucose"]),
        f.dt,
    )
    z = (gp - gm) / gs
    h = im + ins * (
        p["i_offset"]
        + p["i_egp"] * f.egp
        + p["i_meal"] * f.meal
        + p["i_infusion"] * f.infusion
        + p["i_glucose"] * z
    )
    floor = parent["basal_level"] * np.exp(
        -p["suppression_gain"] * np.maximum(0, (parent["fasting_glucose"] - gp) / gs)
    )
    drive = np.maximum(h, floor) + (q if choice and choice["target"] == "I" else 0)
    d_base = (
        um
        - stats["Uii"][0]
        + us * (p["d_offset"] + p["d_glucose"] * z + p["d_tissue"] * f.gt)
    )
    basis, gates = meal_basis(f.meal, f.dt, family)
    return _System(
        f,
        (im, ins),
        us,
        np.exp(p["log_tau_insulin"]),
        np.exp(p["log_tau_action"]),
        gp,
        drive,
        d_base,
        p["d_action"],
        basis,
        gates,
        family == "history_joint",
    )


def fit(
    sequence_endpoint: dict, rows: list[dict], family: str, *, budget: int = BUDGET
) -> dict:
    """Estimate shared corrections on whole training events with a fixed budget."""
    if type(budget) is not int or budget < 1:
        raise ValueError("Require a positive integer evaluation budget")
    ids = [r["trajectory_id"] for r in rows]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not all(i.startswith("train_") for i in ids)
    ):
        raise ValueError("Require distinct public training events")
    system = _system(sequence_endpoint, rows, family)
    scales = np.maximum(0.02, system.basis.std(axis=(0, 1)))
    obs = {k: np.stack([r["targets"][k] for r in rows])[:, 1:] for k in ("I", "U")}
    if not all(np.isfinite(v).all() for v in obs.values()):
        raise ValueError("Require finite training targets")
    parent_scales = sequence_endpoint["parent"]["scales"]
    n = len(scales)
    width = n + (2 if system.joint else 0)
    nobs = obs["I"].size
    penalty = np.sqrt(RIDGE * nobs)
    upper = np.r_[np.full(n, 4.0), np.full(width - n, 1.5)]
    diag = np.eye(width) * penalty
    last_x = None
    cache = None

    def evaluate(x):
        nonlocal last_x, cache
        if not np.array_equal(x, last_x):
            pred, j_i, j_u = system.responses(x, scales, jac=True)
            residual = [
                ((pred[k][:, 1:] - obs[k]) / parent_scales[k]).ravel()
                for k in ("I", "U")
            ]
            gradients = [
                (j[:, 1:] / parent_scales[k]).reshape(-1, width)
                for k, j in (("I", j_i), ("U", j_u))
            ]
            cache = (
                np.concatenate([*residual, penalty * x]),
                np.vstack([*gradients, diag]),
            )
            last_x = x.copy()
        return cache

    result = least_squares(
        lambda b: evaluate(b)[0],
        np.zeros(width),
        jac=lambda b: evaluate(b)[1],
        bounds=(-upper, upper),
        max_nfev=budget,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
    )
    return {
        "family": family,
        "source": sequence_endpoint,
        "fit_ids": ids,
        "coefficients": result.x.tolist(),
        "feature_scales": scales.tolist(),
        "nfev": int(result.nfev),
        "budget": budget,
        "qualified": bool(np.all(np.isfinite(result.fun))),
        "ridge": RIDGE,
        "fit_status": int(result.status),
    }


def predict(endpoint: dict, row: dict) -> dict[str, np.ndarray]:
    """Forecast using only supplied forcings and observed target initial values."""
    model = _system(endpoint["source"], [row], endpoint["family"])
    beta, scales = (
        np.asarray(endpoint[k], dtype=float) for k in ("coefficients", "feature_scales")
    )
    n = model.basis.shape[-1]
    if (
        scales.shape != (n,)
        or beta.shape != (n + 2 * int(model.joint),)
        or np.any(scales <= 0)
        or not np.isfinite(scales).all()
        or not np.isfinite(beta).all()
        or np.any(abs(beta[:n]) > 4)
        or np.any(abs(beta[n:]) > 1.5)
    ):
        raise ValueError("Invalid meal-response coefficients or scales")
    pred = model.responses(beta, scales)
    if any(not np.isfinite(a).all() or a.min() < -1e-8 for a in pred.values()):
        raise ValueError("Unqualified meal-response forecast")
    return {n: a[0] for n, a in pred.items()}
