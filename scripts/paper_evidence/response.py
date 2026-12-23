"""Finite-window checks for a scalar output with constant linear loss.

Only the diagnostic uses later observations. None of these quantities feed
the forecast, or select an equation, a parameter or an intervention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Readout:
    """dy/dt = -decay*y + center + gain*tanh(intercept + slopes @ h)."""

    decay: float
    center: float
    gain: float
    intercept: float
    slopes: tuple[float, ...]

    def __post_init__(self):
        if (
            self.decay < 0
            or not self.slopes
            or not np.isfinite(
                [self.decay, self.center, self.gain, self.intercept, *self.slopes]
            ).all()
        ):
            raise ValueError("Invalid damped output")

    @property
    def lipschitz(self) -> float:
        """Global Euclidean bound with respect to the supplied state coordinates."""
        return abs(self.gain) * math.hypot(*self.slopes)

    def drive(self, latent: np.ndarray) -> np.ndarray:
        return self.center + self.gain * np.tanh(self.intercept + latent @ self.slopes)


def _pair(time, y) -> tuple[np.ndarray, np.ndarray]:
    t, v = np.asarray(time, float), np.asarray(y, float)
    if (
        t.ndim != 1
        or t.size < 2
        or t.shape != v.shape
        or not np.isfinite([t, v]).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Expected aligned finite observations and increasing times")
    return t, v


def retention(decay: float, duration) -> tuple[np.ndarray, np.ndarray]:
    """Decay and integral weight of a constant source on each interval."""
    dt = np.asarray(duration, float)
    if (
        not np.isfinite(decay)
        or decay < 0
        or not np.isfinite(dt).all()
        or (dt <= 0).any()
    ):
        raise ValueError("Invalid decay or time span")
    return np.exp(-decay * dt), dt if decay == 0 else -np.expm1(-decay * dt) / decay


def drive(time, y, decay: float) -> np.ndarray:
    """Exponentially weighted mean source for every adjacent pair. No derivatives."""
    t, v = _pair(time, y)
    a, b = retention(decay, np.diff(t))
    return (v[1:] - a * v[:-1]) / b


def envelope(time, y, readout: Readout) -> dict:
    """Smallest uniform error for an arbitrary source with the given range.

    Start exactly at the measured initial value. Every earlier observation
    interval must intersect the later one after propagation. In one dimension
    the pairwise endpoint inequalities are sufficient as well as necessary.
    This is a bound on a relaxed class, not estimation of new hidden states.
    """
    t, v = _pair(time, y)
    lo = readout.center - abs(readout.gain)
    hi = readout.center + abs(readout.gain)
    best = 0.0
    witness = None
    for j in range(1, len(t)):
        a, b = retention(readout.decay, t[j] - t[:j])
        diff = v[j] - a * v[:j]
        d = np.maximum(diff - b * hi, b * lo - diff)
        d[1:] /= 1 + a[1:]
        i = int(d.argmax())
        if d[i] > best:
            best = float(d[i])
            witness = [float(t[i]), float(t[j])]
    return {"minimum_max_error": best, "witness": witness}


def rk4_weights(decay: float, step: float) -> tuple[float, np.ndarray]:
    """Scalar retention and four positive source weights for one RK4 step."""
    if (
        not math.isfinite(step)
        or not math.isfinite(decay)
        or step <= 0
        or decay < 0
        or decay * step > 1
    ):
        raise ValueError("Need a nonnegative decay with step times decay at most one")
    z = -step * decay
    weights = (
        step / 6 * np.array([1 + z + z**2 / 2 + z**3 / 4, 2 + z + z**2 / 2, 2 + z, 1.0])
    )
    return 1 - decay * float(weights.sum()), weights


def cycle_bound(values, period: float, distance: float, slope: float) -> dict:
    """Three measured endpoints, two equal windows, and a state separation bound.

    The response must have the same autonomous drive function in both
    windows. The mean drive refers to a *fixed* hidden trajectory. No shapes,
    states, model coefficients or comparison windows are optimized here.
    """
    v = np.asarray(values, float)
    if (
        v.shape != (3,)
        or not np.isfinite(v).all()
        or not np.isfinite([period, distance, slope]).all()
        or period <= 0
        or min(distance, slope) < 0
    ):
        raise ValueError("Invalid cycle comparison")
    a, b = map(float, np.diff(v))
    # min_{r in [0,1]} (|b-r*a|-gap)_+ / [2(1+r)].
    # Check the endpoints and the possible zero crossing analytically.
    reversal = a * b <= 0
    delta = abs(b) if reversal else max(0.0, abs(b) - abs(a))
    drift = period * distance * slope
    lower = min((abs(b) - drift) / 2, (abs(b - a) - drift) / 4)
    zero = not reversal and abs(a) >= abs(b)
    return {
        "endpoints": v.tolist(),
        "period": period,
        "max_state_distance": distance,
        "min_required_offset_change": delta,
        "max_allowed_offset_change": drift,
        "min_exact_slope": delta / (period * distance) if distance else None,
        "irreconcilable_equal_states": distance == 0 and delta > 0,
        "minimum_max_error_bound": 0.0 if zero else max(0.0, lower),
    }
