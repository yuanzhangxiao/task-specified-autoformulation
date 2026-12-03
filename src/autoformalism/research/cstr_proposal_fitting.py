"""Fit the audited scalar temperature equations returned in the public 20B trial."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize_scalar

from autoformalism.research.public_signal_equations import _rollout

VARIANTS = (
    "linear_positive",
    "linear_signed",
    "arrhenius_positive",
    "arrhenius_negative",
    "initial_arrhenius_positive",
)
STARTS = 3
SUBSTEPS = 4
INTERIOR = 1e-10
CHANNELS = ("Tf", "Tj", "C")
ACTIVATION_STARTS = (0.0, 0.25, 1.0, 2.0, 4.0, 8.0)


@dataclass(frozen=True)
class Inputs:
    """Precomputed public piecewise-linear covariates and a measured initial."""

    t: np.ndarray
    x: np.ndarray
    initial: float
    rk_steps: tuple


def _inputs(time, initial, supplied) -> Inputs:
    if "T" in supplied:
        raise ValueError("Future target readings must be excluded from inputs")
    t = np.asarray(time, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("Need a strictly increasing time grid")
    x = np.column_stack([supplied[n] for n in CHANNELS]).astype(float)
    if (
        x.shape != (len(t), 3)
        or not np.isfinite(x).all()
        or not np.isfinite(t).all()
        or not math.isfinite(initial)
        or initial <= 0
    ):
        raise ValueError(
            "Need finite aligned public inputs and positive initial Kelvin"
        )
    step = np.diff(t) / SUBSTEPS
    inc = np.diff(x, axis=0) / SUBSTEPS
    steps = tuple(zip(step.tolist(), x[:-1].tolist(), inc.tolist(), strict=True))
    return Inputs(t, x, float(initial), steps)


def _arrhenius(z, ref, theta):
    if z <= 0 or not math.isfinite(z):
        raise ArithmeticError("Temperature left the positive Kelvin domain")
    return math.exp(theta * ((z - ref) / (ref * z)))


def _predict(variant, p, data):
    a, b, g, theta, ref = p
    z = data.initial
    if variant == "initial_arrhenius_positive":
        f, j, c = data.x[0]
        rate = a * (f - z) + b * (j - z) + g * c * _arrhenius(z, ref, theta)
        curve = z + (data.t - data.t[0]) * rate
    elif variant.startswith("linear"):
        curve = _rollout(data.t, data.x, z, np.array([0, -a - b, a, b, g, 0, 0, 0]))
    else:

        def rhs(y, feed, jacket, concentration):
            return (
                a * (feed - y)
                + b * (jacket - y)
                + g * concentration * _arrhenius(y, ref, theta)
            )

        values = [z]
        for h, (f, j, c), (df, dj, dc) in data.rk_steps:
            for _ in range(SUBSTEPS):
                fmid, jmid, cmid = f + df / 2, j + dj / 2, c + dc / 2
                k1 = rhs(z, f, j, c)
                k2 = rhs(z + h * k1 / 2, fmid, jmid, cmid)
                k3 = rhs(z + h * k2 / 2, fmid, jmid, cmid)
                f, j, c = f + df, j + dj, c + dc
                k4 = rhs(z + h * k3, f, j, c)
                z += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            values.append(z)
        curve = np.asarray(values)
    if not np.isfinite(curve).all() or np.min(curve) <= 0:
        raise ArithmeticError("Incomplete or nonpositive temperature forecast")
    return curve


COEFFICIENTS = (
    "feed",
    "jacket",
    "heat_at_reference",
    "activation_temperature",
    "reference_temperature",
)


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Forecast using the initial target and supplied signals."""
    variant = model["variant"]
    if variant not in VARIANTS:
        raise ValueError(f"Unknown equation variant: {variant}")
    p = tuple(float(model["coefficients"][k]) for k in COEFFICIENTS)
    return _predict(variant, p, _inputs(time, initial, supplied))


def _training(rows):
    keys = [row["id"] for row in rows]
    if (
        not rows
        or len(set(keys)) != len(keys)
        or not all(k.startswith("train_") for k in keys)
    ):
        raise ValueError("Only distinct public training events may be fitted")
    events = []
    for row in sorted(rows, key=lambda r: r["id"]):
        y = np.asarray(row["targets"]["T"], dtype=float)
        data = _inputs(row["time"], y[0], row["supplied"])
        if y.shape != data.t.shape or not np.isfinite(y).all() or np.min(y) <= 0:
            raise ValueError("Invalid observed temperature")
        events.append((data, y))
    return events


def _warm_start(events, variant, beta, ref, span):
    matrices, labels = [], []
    sign = -1 if variant == "arrhenius_negative" else 1
    for data, y in events:
        cols = np.column_stack(
            (
                data.x[:, 0] - y,
                data.x[:, 1] - y,
                sign * data.x[:, 2] * np.exp(beta * ((y - ref) / (y * ref)) / span),
            )
        )
        if variant == "initial_arrhenius_positive":
            mat = (data.t - data.t[0])[:, None] * cols[0]
            label = y - y[0]
        else:
            mat = (cols[1:] + cols[:-1]) / 2 * np.diff(data.t)[:, None]
            label = np.diff(y)
        matrices.append(mat / np.sqrt(len(mat)))
        labels.append(label / np.sqrt(len(mat)))
    matrix, response = np.vstack(matrices), np.concatenate(labels)
    low = [INTERIOR, INTERIOR, -np.inf if variant == "linear_signed" else INTERIOR]
    opt = lsq_linear(matrix, response, bounds=(low, np.inf), method="bvls")
    par = list(opt.x)
    if not variant.startswith("linear"):
        par.append(max(INTERIOR, beta))
    return float(np.mean((matrix @ opt.x - response) ** 2)), np.array(par)


def _linear_baseline(events, variant):
    """Profile total exchange rate; fit feed fraction and heat by bounded regression."""
    shortest = min(np.min(np.diff(d.t)) for d, _ in events)
    longest = max(d.t[-1] - d.t[0] for d, _ in events)
    sign = -1 if variant == "arrhenius_negative" else 1

    def profile(log_rate):
        rate = float(np.exp(log_rate))
        blocks, responses = [], []
        for d, y in events:

            def propagate(a, b, g, event=d):
                return _predict("linear_signed", (a, b, g, 0.0, event.initial), event)

            base = propagate(0.0, rate, 0.0)
            unit_feed = propagate(rate, 0.0, 0.0) - base
            # Solve with a positive basis then sign the coefficient for the fit.
            unit_heat = (propagate(0.0, rate, 1.0) - base) * sign
            blocks.append(np.column_stack((unit_feed, unit_heat)) / np.sqrt(len(y)))
            responses.append((y - base) / np.sqrt(len(y)))
        X, z = np.vstack(blocks), np.concatenate(responses)
        elo = INTERIOR / rate
        heat_lo = -np.inf if variant == "linear_signed" else INTERIOR
        result = lsq_linear(
            X, z, bounds=([elo, heat_lo], [1.0 - elo, np.inf]), method="bvls"
        )
        fraction, heat = result.x
        return float(result.cost), np.array(
            [fraction * rate, (1.0 - fraction) * rate, heat]
        )

    grid = np.linspace(
        np.log(max(3 * INTERIOR, 0.001 / longest)), np.log(100 / shortest), 12
    )
    scores = [profile(v) for v in grid]
    best = min(range(len(grid)), key=lambda i: scores[i][0])
    result = minimize_scalar(
        lambda x: profile(x)[0],
        bounds=(grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]),
        method="bounded",
        options={"maxiter": 20},
    )
    return min((scores[best], profile(result.x)), key=lambda r: r[0])[1]


def fit(variant: str, rows: list[dict], *, max_nfev: int = 30) -> dict:
    """Fit global parameters on complete training schedules with equal event weights.

    Activation is optimized in units of the observed inverse-temperature span.
    The sign constraint on heat uses its value at the common reference temperature.
    """
    if variant not in VARIANTS or max_nfev < 1:
        raise ValueError("Unknown equation or invalid optimization budget")
    events = _training(rows)
    targets = np.concatenate([y for _, y in events])
    scale = max(float(np.std(targets)), 1e-9)
    ref = float(np.median(targets))
    # A constant training temperature cannot identify activation.
    span = max(1 / float(targets.min()) - 1 / float(targets.max()), 1 / ref**2)
    nonlin = not variant.startswith("linear")
    sign = -1 if variant == "arrhenius_negative" else 1

    def physical(x):
        return (
            float(x[0]),
            float(x[1]),
            float(x[2]) * sign,
            (float(x[3]) / span if nonlin else 0.0),
            ref,
        )

    length = sum(len(y) for _, y in events)

    def residual(x):
        try:
            p = physical(x)
            result = np.concatenate(
                [
                    (_predict(variant, p, d) - y) / (scale * np.sqrt(len(y)))
                    for d, y in events
                ]
            )
            if np.isfinite(result).all() and np.max(abs(result)) < 1e70:
                return result
        except ArithmeticError:
            pass
        return np.full(length, 1e70)

    def loss(x):
        return float(np.sum(residual(x) ** 2) / len(events))

    def weak(beta):
        return _warm_start(events, variant, beta, ref, span)

    if nonlin:
        profiles = [weak(beta) for beta in ACTIVATION_STARTS]
        i = min(range(len(profiles)), key=lambda j: profiles[j][0])
        optimizer = minimize_scalar(
            lambda b: weak(b)[0],
            method="bounded",
            bounds=(
                ACTIVATION_STARTS[max(0, i - 1)],
                ACTIVATION_STARTS[min(i + 1, len(profiles) - 1)],
            ),
            options={"maxiter": 24, "xatol": 1e-8},
        )
        _, base = min([*profiles, weak(optimizer.x)], key=lambda r: r[0])
        if variant == "initial_arrhenius_positive":
            linear_start = weak(0.0)[1]
        else:
            linear_start = np.r_[_linear_baseline(events, variant), INTERIOR]
        damped = [
            np.r_[base[:3] * f, base[3]] for f in (0.5, 0.25, 0.125, 0.0625, 0.03125)
        ]
        starts = [base, linear_start, min(damped, key=loss)]
    else:
        _, base = weak(0.0)
        starts = [base, _linear_baseline(events, variant), base * 0.5]
    lower = np.full(len(starts[0]), INTERIOR)
    if variant == "linear_signed":
        lower[2] = -np.inf
    best, best_error = None, float("inf")
    diagnostics = []
    for index, candidate in enumerate(starts):
        x = np.maximum(candidate, lower)
        initial_loss = loss(x)
        optimized = least_squares(
            residual, x, bounds=(lower, np.inf), x_scale="jac", max_nfev=max_nfev
        )
        final_loss = float(optimized.fun @ optimized.fun / len(events))
        value, vector = (
            (final_loss, optimized.x)
            if final_loss < initial_loss
            else (initial_loss, x)
        )
        if value < best_error:
            best, best_error = vector.copy(), value
        diagnostics.append(
            {
                "start": index,
                "initial_coefficients": dict(
                    zip(COEFFICIENTS, physical(x), strict=True)
                ),
                "start_nmse": initial_loss,
                "end_nmse": value,
                "nfev": int(optimized.nfev),
                "status": int(optimized.status),
            }
        )
    if best is None or best_error >= 1e69:
        raise ValueError("No finite rollout fit")
    coeffs = dict(zip(COEFFICIENTS, physical(best), strict=True))
    return {
        "variant": variant,
        "coefficients": coeffs,
        "train_nmse": best_error,
        "train_rmse_K": math.sqrt(best_error) * scale,
        "scale_K": scale,
        "max_nfev_per_start": max_nfev,
        "starts": diagnostics,
        "substeps": SUBSTEPS,
        "near_lower_bounds": [
            k
            for k, v, lo in zip(COEFFICIENTS, best, lower, strict=False)
            if v <= lo + 1e-7
        ],
    }
