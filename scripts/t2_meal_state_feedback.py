"""Revise post-meal insulin using causal levels and recent changes of its sources."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from scripts import t2_meal_history_fits as history

FAMILY = "meal_feedback"
RIDGE = 0.0004
BOUND = 4.0


def design(parent: dict, rows: list[dict]):
    """Construct a meal-gated response to forecast glucose and supplied Gt and EGP."""
    sys = history._system(parent, rows, "linear_memory")
    f = sys.forcing
    zero = np.zeros_like(f.g0)
    lag = history.sequence.base.ode._lag
    memory = lag(f.meal, zero, 60.0, f.dt)
    gate = memory / (0.2 + memory)
    glucose = sys.gp / parent["parent"]["normalizers"]["Gp"][1]
    insulin_terms = [gate]
    disposal_terms = [gate]
    for x in (glucose, f.gt, f.egp):
        # The slow level and recent change use observations up to the current time.
        level = x - x[:, :1]
        change = x - lag(x, x[:, 0], 20.0, f.dt)
        insulin_terms.extend(
            [gate * level, gate * change, gate * np.maximum(change, 0)]
        )
        disposal_terms.extend([gate * level, gate * change])
    # Allow responsiveness to glucose excursions to change with their magnitude.
    delta_g = glucose - glucose[:, :1]
    insulin_terms.append(gate * delta_g * abs(delta_g) / (1 + abs(delta_g)))
    sys.basis = np.stack(insulin_terms, axis=-1)
    return sys, np.stack(disposal_terms, axis=-1)[:, :: f.substeps]


def _response(system, terms, scales, beta, *, jac=False):
    n = system.basis.shape[-1]
    f = system.forcing
    s_u = system.disposal_scale
    pred = system.responses(beta[:n], scales[:n], jac=jac)
    if jac:
        pred, ji, ju = pred
    uii = f.uii[:, :: f.substeps]
    # Retain the nonnegative insulin-dependent component in the public balance.
    d = pred["U"] - uii + np.einsum("etn,n->et", terms, s_u * beta[n:] / scales[n:])
    pred["U"] = uii + np.maximum(0, d)
    if not jac:
        return pred
    ji = np.concatenate((ji, np.zeros_like(terms)), axis=-1)
    ju = np.concatenate((ju, terms * (s_u / scales[n:])), axis=-1)
    return pred, ji, ju * (d > 0)[..., None]


def _shape_samples(rows):
    """Select fitting contrasts around post-meal extrema and in the last hour."""
    samples = []
    for e, row in enumerate(rows):
        t = np.asarray(row["time"])
        y = np.asarray(row["targets"]["I"])
        meal = np.flatnonzero(np.asarray(row["inputs"][history.sequence.base.MEAL]) > 0)
        if not len(meal):
            continue
        first = max(0, int(meal[0]) - 1)
        for sign in (-1, 1):
            indices = find_peaks(sign * y[first:], prominence=10.0)[0] + first
            for index in indices:
                for offset in (-12.0, 12.0):
                    neighbor = int(np.argmin(abs(t - t[index] - offset)))
                    if neighbor != index:
                        samples.append((e, index, neighbor))
        if t[-1] - t[first] >= 60:
            samples.append((e, len(t) - 1, int(np.argmin(abs(t - (t[-1] - 60))))))
    return np.asarray(samples, dtype=int).reshape(-1, 3).T


def fit(parent: dict, rows: list[dict], *, budget: int = 480) -> dict:
    """Fit shared coefficients and retain the best target-protected trajectory fit."""
    ids = [r["trajectory_id"] for r in rows]
    if (
        not ids
        or any(not k.startswith("train_") for k in ids)
        or len(set(ids)) != len(ids)
        or set(ids) != set(parent["parent"]["fit_ids"])
    ):
        raise ValueError("Require the parent's distinct training cohort")
    if type(budget) is not int or budget < 1:
        raise ValueError("Require positive evaluation budget")
    system, terms = design(parent, rows)
    scales = np.maximum(
        0.02, np.r_[system.basis.std(axis=(0, 1)), terms.std(axis=(0, 1))]
    )
    target_sd = parent["parent"]["scales"]
    obs = {n: np.stack([r["targets"][n] for r in rows]) for n in ("I", "U")}
    if any(not np.isfinite(o).all() for o in obs.values()):
        raise ValueError("Require finite fitting observations")
    e, k, j = _shape_samples(rows)
    width = len(scales)
    ne = len(ids) * (obs["I"].shape[1] - 1)
    shape_factor = np.sqrt(0.25 * ne / max(1, len(e)))
    reg = np.sqrt(RIDGE * ne)
    zero = np.zeros(width)
    best = zero.copy()
    best_loss = np.inf
    base_errors = None
    calls = 0
    last_x = None
    cached = None

    def evaluate(x):
        nonlocal calls, last_x, cached, best, best_loss, base_errors
        if last_x is not None and np.array_equal(x, last_x):
            return cached
        calls += 1
        pred, ji, ju = _response(system, terms, scales, x, jac=True)
        vi = (pred["I"] - obs["I"]) / target_sd["I"]
        vu = (pred["U"] - obs["U"]) / target_sd["U"]
        ji /= target_sd["I"]
        ju /= target_sd["U"]
        sr = shape_factor * (vi[e, k] - vi[e, j])
        sj = shape_factor * (ji[e, k] - ji[e, j])
        ri, ru = vi[:, 1:].ravel(), vu[:, 1:].ravel()
        err = np.array([np.mean(ri**2), np.mean(ru**2)])
        if base_errors is None:
            base_errors = err
        residual = np.r_[ri, ru, sr, reg * x]
        loss = float(np.mean(residual**2))
        if np.all(err <= base_errors + 1e-12) and loss < best_loss:
            best, best_loss = x.copy(), loss
        cached = (
            residual,
            np.vstack(
                [
                    ji[:, 1:].reshape(-1, width),
                    ju[:, 1:].reshape(-1, width),
                    sj,
                    reg * np.eye(width),
                ]
            ),
        )
        last_x = x.copy()
        return cached

    evaluate(zero)
    result = least_squares(
        lambda x: evaluate(x)[0],
        zero,
        jac=lambda x: evaluate(x)[1],
        bounds=(-BOUND, BOUND),
        max_nfev=budget,
    )
    if calls > budget or not np.isfinite(best_loss):
        raise ValueError("Unqualified state-feedback fit")
    return {
        "family": FAMILY,
        "reference": parent,
        "fit_ids": ids,
        "budget": budget,
        "nfev": calls,
        "parameters": best.tolist(),
        "scales": scales.tolist(),
        "system_status": int(result.status),
        "shape_contrasts": len(e),
        "qualified": True,
    }


def predict(endpoint: dict, row: dict) -> dict:
    """Forecast under the same observation contract as the frozen parent."""
    if endpoint["family"] != FAMILY:
        raise ValueError("Unexpected feedback family")
    system, terms = design(endpoint["reference"], [row])
    width = system.basis.shape[-1] + terms.shape[-1]
    beta, scales = (
        np.asarray(endpoint[k], dtype=float) for k in ("parameters", "scales")
    )
    if (
        beta.shape != (width,)
        or scales.shape != (width,)
        or not np.isfinite([beta, scales]).all()
        or np.any(abs(beta) > BOUND)
        or np.any(scales <= 0)
    ):
        raise ValueError("Invalid feedback coefficients or scales")
    pred = _response(system, terms, scales, beta)
    if any(not np.isfinite(v).all() or v.min() < -1e-9 for v in pred.values()):
        raise ValueError("Unqualified state-feedback forecast")
    return {n: v[0] for n, v in pred.items()}
