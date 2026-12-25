"""Independently propagate selected conditional laws, and test grid sensitivity."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.signal import lfilter

from .conditional import Law, Panel


def propagated(
    t: np.ndarray, inputs: np.ndarray, tau: float, start: float
) -> np.ndarray:
    """Propagate [memory, driver, slope] with a matrix exponential."""
    dt = np.diff(t)
    times, ids = np.unique(dt, return_inverse=True)
    generator = np.array([[-1 / tau, 1 / tau, 0], [0, 0, 1], [0, 0, 0]])
    factors = np.array([expm(generator * h)[0] for h in times])[ids]
    drive = factors[:, 1] * inputs[:, :-1] + factors[:, 2] * np.diff(inputs) / dt
    previous = np.full(len(inputs), start, float)
    if len(times) == 1:
        decay = factors[0, 0]
        return lfilter([1], [1, -decay], drive, axis=1, zi=decay * previous[:, None])[0]
    output = []
    for (decay, _, _), addition in zip(factors, drive.T, strict=True):
        previous = decay * previous + addition
        output.append(previous)
    return np.asarray(output).T


def _predictors(p: Panel, law: Law) -> np.ndarray:
    values = p.signals[law.driver]
    if law.tau > 0:
        z = propagated(p.times, values, law.tau, law.initial)
    else:
        z = values[:, 1:]
    q = np.ones_like(z)
    if law.gate is not None:
        x = p.signals[law.gate][:, 1:]
        q = x / (law.half + x)
    return np.column_stack([q.ravel(), (q * z).ravel()])


def _profile(p: Panel, law: Law) -> tuple[Law, np.ndarray]:
    y = p.response[:, 1:].ravel()
    basis = _predictors(p, law)
    coeff = np.linalg.lstsq(basis, y, rcond=None)[0]
    error = basis @ coeff - y
    return replace(
        law,
        offset=float(coeff[0]),
        gain=float(coeff[1]),
        train_mse=float(error @ error / len(y)),
    ), error


def refine(p: Panel, law: Law) -> Law:
    """Only move shape parameters in the same interval, on fitting events."""
    limits, initial, keys = [], [], []
    if law.tau > 0:
        initial.append(law.tau)
        limits.append([np.diff(p.times).min() / 4, 2 * np.ptp(p.times)])
        keys.append("tau")
    if law.half is not None:
        x = p.signals[law.gate][:, 1:]
        initial.append(law.half)
        limits.append(np.median(x[x > 0]) * np.array([0.01, 100]))
        keys.append("half")
    if not keys:
        return law

    def instance(logarithms):
        return replace(
            law, **dict(zip(keys, map(float, np.exp(logarithms)), strict=True))
        )

    def residual(logarithms):
        return _profile(p, instance(logarithms))[1]

    lo, hi = np.log(np.asarray(limits)).T
    result = least_squares(
        residual, np.log(initial).clip(lo, hi), bounds=(lo, hi), max_nfev=80
    )
    if not result.success:
        raise ArithmeticError("Local sensitivity check failed to converge")
    candidate, _ = _profile(p, instance(result.x))
    return min((law, candidate), key=lambda model: model.train_mse)


def _predict(p: Panel, law: Law) -> np.ndarray:
    return _predictors(p, law) @ np.array([law.offset, law.gain])


def verify_omission(panel: Panel, omitted: int, record: dict) -> dict:
    train = panel.rows(np.arange(len(panel.response)) != omitted)
    test = panel.rows(np.array([omitted]))
    results = {}
    for key, data in record.items():
        law = Law(**data["law"])
        if law.tau > 0 and law.initial != float(
            np.median(train.signals[law.driver][:, 0])
        ):
            raise ArithmeticError("Unexpected history initialization")
        predicted = _predict(test, law)
        original, _ = _profile(train, law)
        gap = float(np.max(abs(predicted - data["predicted"])))
        score = float(np.mean((predicted - test.response[0, 1:]) ** 2))
        if (
            gap > 1e-9
            or not np.isclose(original.train_mse, law.train_mse, rtol=1e-9, atol=1e-12)
            or not np.isclose(score, data["mse"], rtol=1e-9, atol=1e-12)
        ):
            raise ArithmeticError("Independent flow or coefficient check failed")
        sensitivity = refine(train, original)
        delta = _predict(test, sensitivity) - test.response[0, 1:]
        results[key] = {
            "max_absolute_disagreement": gap,
            "predicted_mse": score,
            "refined": asdict(sensitivity),
            "refined_mse": float(delta @ delta / len(delta)),
        }
    return results
