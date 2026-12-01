"""Fit causal short- and long-timescale revisions of a fitted T2 meal response."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from scripts import t2_meal_local_response as local

MODES = ("peak", "recovery", "joint")
ANCHORS = ("fitted", "parent")
PENALTIES = {"regular": 1e-3, "weak": 1e-5}
PROTOCOL = "t2-meal-feature-revision-1"
ode = local.hist.sequence.base.ode


@dataclass
class Design:
    """Dense causal response features and the parent's three target balances."""

    system: local.hist._System
    matrix: np.ndarray
    insulin: np.ndarray
    disposal: np.ndarray


def filter_columns(
    signal: np.ndarray, times: tuple[float, ...], dt: float
) -> list[np.ndarray]:
    """Represent level, change and curvature with stable causal filter states."""
    out = [signal]
    for tau in times:
        slow = ode._lag(signal, signal[:, 0], tau, dt)
        trend = signal - slow
        curvature = trend - ode._lag(trend, trend[:, 0], tau, dt)
        out.extend((trend, curvature))
    return out


def design(endpoint: dict, rows: list[dict], mode: str, anchor: str) -> Design:
    """Form features using meal, supplied glucose sources and simulated glucose."""
    if mode not in MODES or anchor not in ANCHORS:
        raise ValueError("Unknown filter family or reference model")
    reference = endpoint["reference"]
    sys, x, gate = local.coordinates(reference, rows)
    f = sys.forcing
    times = {
        "peak": (5.0, 20.0),
        "recovery": (35.0, 90.0),
        "joint": (5.0, 20.0, 35.0, 90.0),
    }[mode]
    kernel = local.basis(
        x,
        gate,
        np.asarray(endpoint["centers"]),
        np.asarray(endpoint["scale"]),
        endpoint["width"],
    )
    base = local._base_i(sys)
    if anchor == "fitted":
        log_response = ode._lag(
            kernel @ np.asarray(endpoint["alpha"]), np.zeros_like(f.i0), local.TAU, f.dt
        )
        base = base * np.exp(np.clip(log_response, -3, 3))
    columns = [gate]
    for j in (0, 2, 4):
        delta = x[..., j]
        features = filter_columns(delta, times, f.dt)
        # The signed level permits an asymmetric response on rising and falling limbs.
        # Source levels allow different sensitivities after a larger meal.
        columns.extend(gate * v for v in features)
        level = np.tanh(delta)
        columns.extend(gate * v * level for v in features)
    for tau in times:
        stage = f.meal
        for _ in range(3):
            stage = ode._lag(stage, np.zeros_like(f.i0), tau, f.dt)
            columns.append(stage)
    raw = np.stack(columns, axis=-1)
    return Design(
        sys, local._lag_basis(raw, f.dt), base, kernel @ np.asarray(endpoint["beta"])
    )


def _positive_coordinate(values: np.ndarray) -> np.ndarray:
    """Inverse softplus in concentration units with a fixed 1 pmol/L scale."""
    if np.min(values) <= 0 or not np.isfinite(values).all():
        raise ValueError("Require strictly positive finite training insulin")
    return values + np.log(-np.expm1(-values))


def outputs(data: Design, alpha: np.ndarray, beta: np.ndarray) -> dict[str, np.ndarray]:
    """Propagate the revised insulin into disposal."""
    f, sys = data.system.forcing, data.system
    insulin = np.logaddexp(0, _positive_coordinate(data.insulin) + data.matrix @ alpha)
    disposal = local._disposal(sys, insulin) + sys.disposal_scale * (
        data.disposal + data.matrix @ beta
    )
    sampled = slice(None, None, f.substeps)
    curves = {
        "Gp": sys.gp[:, sampled],
        "I": insulin[:, sampled],
        "U": (f.uii + np.maximum(disposal, 0))[:, sampled],
    }
    if any(np.min(v) < 0 or not np.isfinite(v).all() for v in curves.values()):
        raise ValueError("Unqualified filtered-source forecast")
    return curves


def _ridge(
    matrix: np.ndarray, y: np.ndarray, weight: np.ndarray, penalty: float
) -> np.ndarray:
    """Equalize feature scales and solve the shared strictly convex linear fit."""
    a = matrix.reshape(-1, matrix.shape[-1])
    scales = np.maximum(np.sqrt(np.mean(a * a, axis=0)), 1e-3)
    a = a / scales
    w = weight.ravel()
    gram = a.T @ (a * w[:, None])
    gram.flat[:: gram.shape[0] + 1] += penalty * w.sum()
    return solve(gram, a.T @ (w * y.ravel()), assume_a="pos") / scales


def fit(endpoint: dict, rows: list[dict], mode: str, anchor: str, penalty: str) -> dict:
    """Fit two coefficient vectors on the baseline fitting cohort."""
    ids = [r["trajectory_id"] for r in rows]
    if (
        not ids
        or any(not i.startswith("train_") for i in ids)
        or len(set(ids)) != len(ids)
        or set(ids) != set(endpoint["fit_ids"])
        or set(ids) != set(endpoint["reference"]["parent"]["fit_ids"])
        or penalty not in PENALTIES
    ):
        raise ValueError("Invalid filter fitting cohort or penalty")
    data = design(endpoint, rows, mode, anchor)
    f = data.system.forcing
    sample = slice(None, None, f.substeps)
    z = data.matrix[:, sample][:, 1:]
    insulin, disposal = (
        np.stack([ode._vector(r, "targets", k) for r in rows]) for k in ("I", "U")
    )
    weight = np.ones_like(insulin)
    for j, r in enumerate(rows):
        t = np.asarray(r["time"])
        rate = np.asarray(r["inputs"][ode.MEAL])
        if np.max(rate) <= 0:
            continue
        onset = int(np.flatnonzero(rate > 0)[0])
        if mode in ("peak", "joint"):
            peak = onset + int(np.argmax(insulin[j, onset:]))
            weight[j, abs(t - t[peak]) <= 10] += 3
        if mode in ("recovery", "joint"):
            weight[j, t >= t[-1] - 60] += 3
    target = _positive_coordinate(insulin) - _positive_coordinate(
        data.insulin[:, sample]
    )
    alpha = _ridge(z, target[:, 1:], weight[:, 1:], PENALTIES[penalty])
    revised = np.logaddexp(0, _positive_coordinate(data.insulin) + data.matrix @ alpha)
    rel = (
        disposal - (f.uii + local._disposal(data.system, revised))[:, sample]
    ) / data.system.disposal_scale
    beta = _ridge(
        z,
        (rel - data.disposal[:, sample])[:, 1:],
        np.ones_like(weight[:, 1:]),
        PENALTIES[penalty],
    )
    return {
        "protocol": PROTOCOL,
        "baseline": endpoint,
        "mode": mode,
        "anchor": anchor,
        "penalty": penalty,
        "alpha": alpha.tolist(),
        "beta": beta.tolist(),
        "fit_ids": sorted(ids),
        "linear_solves": 2,
    }


def predict(model: dict, row: dict) -> dict[str, np.ndarray]:
    """Forecast with time-zero observations and causal sources."""
    if model["protocol"] != PROTOCOL or model["penalty"] not in PENALTIES:
        raise ValueError("Unknown filtered-source model")
    data = design(model["baseline"], [row], model["mode"], model["anchor"])
    a, b = (np.asarray(model[k], dtype=float) for k in ("alpha", "beta"))
    if (
        a.shape != (data.matrix.shape[-1],)
        or a.shape != b.shape
        or not np.isfinite((a, b)).all()
    ):
        raise ValueError("Invalid fitted response coefficients")
    return {k: v[0] for k, v in outputs(data, a, b).items()}
