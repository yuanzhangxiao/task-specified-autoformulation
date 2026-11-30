"""Bound raw forecast NMSE over the entire synthetic recession-task envelope.

This proof computes no generated trajectories or sampled outcomes. A finite
cover encloses every rate, every fitting initial of one specified event, and
every forecast initial. Measurement bounds cover any joint noise realization.
Positive floating-point operations use outward rounding. The power-one flow
uses elementary exponential inequalities to avoid relying on libm precision.

The real-valued flow bounds allow an extra 1e-7 in each observed or fitted
prediction for the registered double-precision generator's flow, rate-slack,
grid interpolation, and score arithmetic. The certificate assumes floating
point errors smaller than this margin, binary64 round-to-nearest arithmetic,
and correctly rounded real square root. It is specific to the simulated
population, acquisition times, noise and fitting tolerance.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts import decision_calibration_tasks as generator

# Enlarge the decimal support to include both endpoints and grid roundoff.
RATES = (0.249999, 0.850001)
INITIALS = (0.349999, 2.000001)
POWERS = (1.0, 1.25, 1.5)
RAW_NMSE_LIMIT = 32.0
MARGIN = 1e-7
GENERATOR_SHA256 = "9dd8ca5cadb8e2d5a0932982bdb30dbb3458d749b3222e01532949104333a37f"


def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def _flow(x, k, t, power: float, upper: bool):
    """Enclose one analytic flow evaluation at binary64 endpoints."""
    outside, inside = (_up, _down) if upper else (_down, _up)
    if power == 1:
        # For a>=0, (1-a/m)^m <= exp(-a) <= 1/(1+a/m)^m if a<m.
        m = 8192
        a = inside(inside(k * t) / m)
        if upper:
            # Upper exp bound uses a lower a and denominator.
            base = inside(1 + a)
            for _ in range(13):
                base = inside(base * base)
            return outside(x / base)
        # Lower exp bound uses a larger a and a smaller base.
        base = outside(1 - a)
        if np.any(base < 0):
            raise ValueError("Exponential bound exhausted its positive domain")
        for _ in range(13):
            base = outside(base * base)
        return outside(x * base)
    if power not in (1.25, 1.5):
        raise ValueError("Unregistered power")
    # x(t) = (x(0)^(-r) + r*k*t)^(-1/r). Reverse rounding for reciprocals.
    root = outside(np.sqrt(x))
    if power == 1.25:
        root = outside(np.sqrt(root))
    base = inside(inside(1 / root) + inside((power - 1) * inside(k * t)))
    inverse = outside(1 / base)
    value = outside(inverse * inverse)
    return outside(value * value) if power == 1.25 else value


def _training_rate_bounds(klo, khi, z, t, power, candidate):
    """Enclose all fit-eligible rates using one observed fitting endpoint."""
    width = generator.NOISE + generator.TOLERANCE + MARGIN
    # True rate runs along axis 0 and the unknown training initial along axis 1.
    low_response = _down(_flow(z[:-1], khi, t, power, False) - width)
    high_response = _up(_flow(z[1:], klo, t, power, True) + width)
    if np.any(_flow(z[1:], 4.0, t, candidate, True) >= low_response):
        raise ValueError("Need a higher enclosing coefficient ceiling")

    def bisect(lower: bool):
        left = np.zeros_like(low_response)
        right = np.full_like(low_response, 4.0)
        for _ in range(16):
            mid = (left + right) / 2
            if lower:
                # All smaller rates are impossible if even this lower prediction
                # exceeds the maximum permitted measurement.
                keep_left = _flow(z[:-1], mid, t, candidate, False) > high_response
            else:
                # All larger rates are impossible if even this upper prediction
                # lies below the minimum permitted measurement.
                keep_left = _flow(z[1:], mid, t, candidate, True) >= low_response
            left = np.where(keep_left, mid, left)
            right = np.where(keep_left, right, mid)
        return left.min(axis=1) if lower else right.max(axis=1)

    return bisect(True), bisect(False)


def _maximum(power: float, candidate: float, wide: bool) -> float:
    """Cover one task and fitted power using all possible forecast initials."""
    k = np.linspace(*RATES, 121)[:, None]
    z = np.linspace(*((1.139999, 1.260001) if wide else (0.949999, 1.050001)), 81)
    low_rate, high_rate = _training_rate_bounds(
        k[:-1], k[1:], z, 2.0 if wide else 0.3, power, candidate
    )
    x = np.linspace(*INITIALS, 301)[None, :]
    noise = generator.NOISE + MARGIN
    y_low, y_high = [], []
    upper_sse = 0.0
    for t in generator.TIMES * 2:
        lo = _down(_flow(x[:, :-1], k[1:], t, power, False) - noise)
        hi = _up(_flow(x[:, 1:], k[:-1], t, power, True) + noise)
        y_low.append(lo)
        y_high.append(hi)
        pred_lo = _down(
            _flow(x[:, :-1], high_rate[:, None], t, candidate, False) - MARGIN
        )
        pred_hi = _up(_flow(x[:, 1:], low_rate[:, None], t, candidate, True) + MARGIN)
        err = np.maximum(_up(hi - pred_lo), _up(pred_hi - lo))
        upper_sse = _up(upper_sse + _up(err * err))
    # Var(Y) = N^-2 sum_{i<j}(Y_i-Y_j)^2. Observed within-event variance
    # lower-bounds that event's contribution to variance around the pooled mean.
    lower_pairs = 0.0
    for i, lo in enumerate(y_low):
        for hi in y_high[i + 1 :]:
            gap = np.maximum(0.0, _down(lo - hi))
            lower_pairs = _down(lower_pairs + _down(gap * gap))
    if np.any(lower_pairs <= 0):
        raise ValueError("Could not bound pooled variance away from zero")
    return float(_up(_up(len(y_low) * upper_sse) / lower_pairs).max())


def certify() -> dict:
    """Return raw single-event (and consequently pooled) NMSE upper bounds."""
    if sha256(Path(generator.__file__).read_bytes()).hexdigest() != GENERATOR_SHA256:
        raise ValueError("The generator changed; verify the mathematical envelope")
    if (generator.NOISE, generator.TOLERANCE) != (0.007, 0.015) or not np.array_equal(
        generator.TIMES, np.arange(1, 9) / 8
    ):
        raise ValueError("Unregistered acquisition or measurement envelope")
    bounds = {
        f"{design}/{p}/{q}": _maximum(p, q, design == "wide")
        for design in ("wide", "narrow")
        for p in POWERS
        for q in (1.0, 1.5)
    }
    if max(bounds.values()) >= RAW_NMSE_LIMIT:
        raise ValueError("The proposed raw NMSE limit was not certified")
    return {
        "generator_sha256": GENERATOR_SHA256,
        "upper_by_design_true_candidate": bounds,
        "raw_nmse_limit": RAW_NMSE_LIMIT,
    }


if __name__ == "__main__":
    print(json.dumps(certify(), indent=2))
