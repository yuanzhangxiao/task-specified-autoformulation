"""Conservative replay of positive mechanism tests in rational arithmetic.

The estimators and proposed equations remain numerical. For testing, the
serialized predictions may be any fixed real vectors chosen before B. Only
the final claim needs a certificate. Binary64 observations, forecasts and
declared standard deviations are treated as the numbers actually supplied.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

import numpy as np

from . import power


@dataclass(frozen=True)
class Readings:
    observed: np.ndarray
    forecasts: np.ndarray
    sd: np.ndarray
    costs: tuple[int, ...]

    @classmethod
    def build(cls, evidence: list[dict], issued: dict, scales: dict) -> Readings:
        def flatten(outputs):
            return np.hstack(
                [np.asarray(r[k][1:], float) for k in sorted(scales) for r in outputs]
            )

        if not evidence or not scales:
            raise ValueError("Expected observations and error scales")
        y = flatten([r["targets"] for r in evidence])
        sd = np.repeat(
            [float(scales[k]) for k in sorted(scales)],
            sum(len(r["time"]) - 1 for r in evidence),
        )
        members = issued["members"]
        names = sorted(members)
        if "constant" not in members:
            raise ValueError("Missing anchor forecast")
        f = np.stack([flatten(members[n]["prediction"]) for n in names])
        c = tuple(members[n]["cost"] for n in names)
        if (
            not len(y)
            or f.shape[1] != len(y)
            or y.shape != sd.shape
            or np.any(sd <= 0)
            or not all(np.isfinite(v).all() for v in (y, f, sd))
            or any(type(k) is not int or not 0 <= k <= 10000 for k in c)
        ):
            raise ValueError("Invalid evidence layout, scales or costs")
        return cls(y, f, sd, c)

    def resolution(self) -> float:
        """Maximum storage spacing in noise units for data and model levels."""
        size = np.maximum(abs(self.observed), np.max(abs(self.forecasts), axis=0))
        return float(np.max(np.spacing(size) / self.sd))


BITS = 192
DEN = 1 << BITS
MAX_E = 1 << 50
ROUNDS = 96


def weighted_lower(w: Fraction, exponent: Fraction) -> Fraction:
    """Return a rigorous lower bound on w times exp(exponent), capped at 2^50.

    Repeated squaring with downward rounding uses only integers. The cap,
    very negative exponents and early stopping can only lose evidence.
    """
    if not 0 < w <= 1:
        raise ValueError("Invalid multiplier")
    if exponent <= -BITS:
        return Fraction(0)
    if exponent >= w.denominator.bit_length() + 51:
        # e>2 and the numerator is at least one.
        return Fraction(MAX_E)
    k = ROUNDS + max(
        0, abs(exponent.numerator).bit_length() - exponent.denominator.bit_length()
    )
    base = DEN + (DEN * exponent.numerator) // (exponent.denominator << k)
    if base <= 0:
        return Fraction(0)
    for _ in range(k):
        base = (base * base) // DEN
    return min(Fraction(MAX_E), w * Fraction(base, DEN))


def lower_weights(costs: tuple[int, ...]) -> tuple[Fraction, ...]:
    """Lower bounds for normalized 2^(-cost/2) with 10% outside mass."""
    if not costs or any(type(k) is not int or not 0 <= k <= 10000 for k in costs):
        raise ValueError("Invalid model costs")
    low = isqrt((DEN * DEN) // 2)

    def number(k, increase):
        return Fraction((low + increase) if k % 2 else DEN, DEN << (k // 2))

    upper = sum(number(k, 1) for k in costs)
    return tuple(Fraction(9, 10) * number(k, 0) / upper for k in costs)


def _blocks(group: np.ndarray, n: int):
    if group.shape != (n,) or group.dtype.kind not in "iu":
        raise ValueError("Invalid equality partition")
    groups = {}
    for i, k in enumerate(group):
        groups.setdefault(k, []).append(i)
    return [tuple(indices) for indices in groups.values() if len(indices) > 1]


def gaussian(data: Readings, group: np.ndarray, anchor: int) -> Fraction:
    """Lower bound the marginal contrast e-value, summed over all components."""
    blocks = _blocks(group, len(data.observed))
    if not 0 <= anchor < len(data.forecasts):
        raise ValueError("Invalid persistence index")
    if not blocks:
        return Fraction(1)
    d = sum(len(g) - 1 for g in blocks)

    def residual_sum(m):
        total = Fraction(0)
        for indices in blocks:
            xi = [
                (
                    Fraction(float(data.observed[i]))
                    - (Fraction(float(m[i])) if m is not None else 0)
                )
                / Fraction(float(data.sd[i]))
                for i in indices
            ]
            total += sum(x * x for x in xi) - sum(xi) ** 2 / len(xi)
        return total

    base = residual_sum(None)
    if not base:
        # The Gaussian density at zero is maximal for the unit-scale null.
        return Fraction(0)
    errors = [residual_sum(m) for m in data.forecasts]
    out = sum(
        weighted_lower(w, (base - v) / 2)
        for v, w in zip(errors, lower_weights(data.costs), strict=True)
    )
    for s in (Fraction(5, 4), Fraction(2), Fraction(4), Fraction(8), Fraction(16)):
        out += weighted_lower(
            Fraction(1, 50) / s**d, (base - errors[anchor] / (s * s)) / 2
        )
    return out


def positive(data: Readings, plan: power.Design) -> bool:
    """Verify every signed contrast without normalizing large absolute levels."""
    if len(plan.pairs) != plan.needed or len(data.observed) != plan.width:
        return False
    used = set()

    def q(x):
        return Fraction(float(x))

    for p in plan.pairs:
        if used.intersection(p.events) or len(set(p.events)) != 2:
            raise ValueError("Pairs must be disjoint")
        used.update(p.events)
        dot = sum(
            (q(data.observed[i]) / q(data.sd[i]) - q(data.observed[j]) / q(data.sd[j]))
            * q(v)
            for i, j, v in zip(p.left, p.right, p.direction, strict=True)
        )
        if dot <= 0:
            return False
    return True
