"""Exact memory response to piecewise-linear forcing and a continuous loss bound.

These are single-term fitting comparisons. No task or channel names enter the
equations. The response g=z/(K+z), z'=r(x-z), is also the solution of
g'=r(1-g)[(1-g)x/K-g]. The fitted coefficient multiplying g is unrestricted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from autoformalism.research.trajectory_function_fitting import _rows

# Coordinates are log2 of the dimensionless rate and half saturation.
DOMAIN = (-2.0, 7.0, -6.0, 2.0)
PAD = 1e-10


@dataclass(frozen=True)
class Panel:
    """All training events for a single driver and target on equal-sized grids."""

    t: np.ndarray
    x: np.ndarray
    b: np.ndarray
    duration: float
    scale: float
    lo: float
    span: float


def prepare(rows: list[dict], source: str, target: str) -> Panel:
    """Use only supplied signals and the observed initial value to forecast."""
    train = _rows(rows, "train")
    t = np.array([r.time for r in train], float)
    t -= t[:, :1]
    duration = float(t[:, -1].max())
    t /= duration
    x = np.array([(r.inputs | r.auxiliaries)[source] for r in train], float)
    y = np.array([r.targets[target] for r in train], float)
    lo, span = float(x.min()), float(np.ptp(x))
    scale = float(y.std())
    if (
        not np.isfinite([lo, span, duration, scale]).all()
        or min(span, duration, scale) <= 0
        or np.min(np.diff(t)) < 1e-10
    ):
        raise ValueError("Require finite, varying series and separated time knots")
    b = ((y[:, 1:] - y[:, :1]) / scale).ravel()
    return Panel(t, (x - lo) / span, b, duration, scale, lo, span)


def memory(t: np.ndarray, x: np.ndarray, rate: float) -> np.ndarray:
    """Compute the convolution exactly in real arithmetic, starting at zero."""
    if not 0 < rate <= 128:
        raise ValueError("Rate outside the normalized domain")
    h = rate * np.diff(t, axis=1)
    # Integrate two linear hat functions against the exponential kernel.
    left = -np.expm1(-h) / h
    inc = (left - np.exp(-h)) * x[:, :-1] + (1 - left) * x[:, 1:]
    # Integrating factor stays below exp(128) on the normalized horizon.
    w = np.exp(rate * t[:, 1:])
    return np.clip(np.cumsum(inc * w, axis=1) / w, 0, 1).ravel()


def profile(
    z: np.ndarray, b: np.ndarray, k: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Solve every linear gain analytically at one rate for a vector of K."""
    g = z / (k[:, None] + z)
    # Identical reduction order for a single corner and an exhaustive batch.
    d = np.sum(g * g, axis=1)
    cross = np.sum(g * b, axis=1)
    gain = np.divide(cross, d, out=np.zeros_like(d), where=d > 0)
    residual = g * gain[:, None] - b
    return gain, np.sum(residual * residual, axis=1) / len(b)


def projected_bound(
    b_rms: float, corner_loss: float, min_rms: float, radius2: float, error: float
) -> float:
    """Bound profiled MSE from multilinear interpolation of the feature.

    At any point let H be a convex combination of corner vectors g_i, with
    RMS(g-H) <= error. The variance identity lower bounds MSE(b-aH)
    by corner_loss - a² radius2. The optimal gain has magnitude no more
    than RMS(b)/min_rms. The reverse triangle inequality gives the result.
    """
    if not all(
        math.isfinite(k) and k >= 0
        for k in (b_rms, corner_loss, min_rms, radius2, error)
    ):
        raise ValueError("Invalid loss bound inputs")
    if min_rms <= PAD:
        return 0.0
    mag = (b_rms + PAD) / (min_rms - PAD)
    var = max(0.0, corner_loss - mag**2 * radius2)
    first = max(0.0, math.sqrt(var) - mag * (error + PAD)) ** 2
    # A second relaxation via the maximum length of the projection on
    # a corner direction. Especially useful for weakly explanatory drivers.
    signal = math.sqrt(max(0.0, b_rms**2 - corner_loss) + PAD * (1 + b_rms**2))
    denom = min_rms - PAD
    eta = (error + PAD) / denom
    cap = signal * math.sqrt((1 + eta) ** 2 + radius2 / denom**2) + b_rms * eta
    second = b_rms**2 - cap**2
    return max(0.0, max(first, second) - PAD * (1 + b_rms**2))


def enclosure(z0, z1, slow, dp, q0, q1) -> tuple[float, float, float]:
    """Bound feature size, corner variance and interpolation error on a log cell.

    dp is log(r1/r0), slow is z at r0/2. The log-rate second derivative
    kernel has absolute value <= 2 exp(dp) times that slower kernel.
    PWL signals are in [0,1]. The three returned bounds are in RMS units
    except the variance, which is in squared RMS units.
    """
    k0, k1 = 2.0**q0, 2.0**q1
    ratio = math.exp(dp)
    # Additionally |z_pp| <= sqrt(5)/2 by centering the kernel.
    dz = dp**2 / 8 * np.minimum(math.sqrt(5) / 2, 2 * ratio * slow)
    a, c = np.minimum(z0, z1), np.maximum(z0, z1)
    # For l<=r<=h, k_h/(h/l) <= k_r <= (h/l) k_l pointwise.
    low = np.maximum(a - dz, z1 / ratio)
    high = np.minimum(np.minimum(c + dz, ratio * z0), 1.0)
    size = low / (k1 + low)
    width = c / (k0 + c) - a / (k1 + a)
    # Interpolate z, then compose with h_K, then interpolate log K.
    delta2 = (c - a) ** 2 * 0.25

    def remainder(k):
        return k / (k + low) ** 2 * (dz + delta2 / (k + low))

    e = np.maximum(remainder(k0), remainder(k1))
    dq = (q1 - q0) * math.log(2)
    e += dq**2 / 8 * np.minimum(1 / (6 * math.sqrt(3)), high / (k0 + high))
    n = len(a)
    return (
        math.sqrt(size @ size / n),
        float(width @ width / (4 * n)),
        math.sqrt(e @ e / n),
    )


class Surface:
    """Exact conditional solutions and continuous cell bounds for one panel."""

    def __init__(self, panel: Panel):
        self.panel = panel
        self.rms = math.sqrt(float(panel.b @ panel.b / len(panel.b)))
        self.z = lru_cache(maxsize=512)(lambda p: memory(panel.t, panel.x, 2.0**p))
        self.values: dict[tuple[float, float], tuple[float, float]] = {}
        self.best = (math.inf, 0.0, 0.0)
        self.bounds = 0

    def visit(self, p: float, qs) -> None:
        """Evaluate missing pairs in small batches, keeping deterministic ties."""
        new = [q for q in qs if (p, q) not in self.values]
        if not new:
            return
        z = self.z(p)
        for j in range(0, len(new), 16):
            part = new[j : j + 16]
            a, loss = profile(z, self.panel.b, np.array([2.0**q for q in part]))
            if not np.isfinite([a, loss]).all():
                raise ArithmeticError("Invalid profile")
            for q, x, y in zip(part, a, loss, strict=True):
                self.values[p, q] = (float(y), float(x))
                self.best = min(self.best, (float(y), p, q))

    def lower(self, cell: tuple[float, ...]) -> float:
        """Requires no optimality assumption about the nonlinear fit."""
        p0, p1, q0, q1 = cell
        if not (-2 <= p0 <= p1 <= 7 and -6 <= q0 <= q1 <= 2):
            raise ValueError("Invalid cell")
        self.bounds += 1
        for p in (p0, p1):
            self.visit(p, [q0, q1] if q0 != q1 else [q0])
        loss = min(self.values[p, q][0] for p in (p0, p1) for q in (q0, q1))
        geom = enclosure(
            self.z(p0), self.z(p1), self.z(p0 - 1), (p1 - p0) * math.log(2), q0, q1
        )
        return projected_bound(self.rms, loss, *geom)

    def result(self) -> dict:
        loss, p, q = self.best
        return {
            "loss": loss,
            "log2_rate": p,
            "log2_k": q,
            "gain": self.values[p, q][1],
            "profiles": len(self.values),
            "cells": self.bounds,
            "convolutions": self.z.cache_info().misses,
        }
