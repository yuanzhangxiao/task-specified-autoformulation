"""Tight bounds for the best monotone link from one fixed coordinate to a sensor.

Binary64 samples are treated as given. Means and order comparisons use integer
arithmetic. This is *not* an enclosure of integration or measurement error.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby

import numpy as np

# Floor and ceil each nonnegative block cost independently on this rational grid.
UNITS = 1 << 96


@dataclass(frozen=True)
class Response:
    values: list[int]
    weights: list[int]
    weight: int
    denominator: int

    @classmethod
    def build(cls, values: np.ndarray, sizes: Iterable[int]) -> Response:
        """Common positive observation scale and exact, equal event weights."""
        lengths = list(map(int, sizes))
        if (
            values.ndim != 1
            or not np.isfinite(values).all()
            or not lengths
            or len(values) != sum(lengths)
            or min(lengths) < 1
        ):
            raise ValueError("Invalid sensor or event lengths")
        ratios = [float(v).as_integer_ratio() for v in values]
        unit = max(d for _, d in ratios)
        y = [p * (unit // d) for p, d in ratios]
        base = math.lcm(*lengths)
        w = [base // n for n in lengths for _ in range(n)]
        total = sum(w)
        first = sum(a * b for a, b in zip(w, y, strict=True))
        second = sum(a * b * b for a, b in zip(w, y, strict=True))
        return cls(y, w, total, second * total - first * first)

    def direction(self, x: np.ndarray, order: np.ndarray) -> dict:
        """Pool adjacent violating blocks. Collapse equal coordinates first."""
        stack = []
        for _, ties in groupby(order.tolist(), key=x.__getitem__):
            w = s = q = 0
            for i in ties:
                a, v = self.weights[i], self.values[i]
                w += a
                s += a * v
                q += a * v * v
            while stack and stack[-1][1] * w > s * stack[-1][0]:
                b, c, d = stack.pop()
                w, s, q = w + b, s + c, q + d
            stack.append((w, s, q))
        low = extra = 0
        for w, s, q in stack:
            value, remainder = divmod(
                (q * w - s * s) * self.weight * UNITS, w * self.denominator
            )
            low += value
            extra += int(bool(remainder))
        return {
            "blocks": len(stack),
            "low_units": str(low),
            "high_units": str(low + extra),
        }

    def bound(self, x: np.ndarray) -> dict:
        """Enclose the minimum NMSE over either orientation, including all ties."""
        if x.ndim != 1 or len(x) != len(self.values) or not np.isfinite(x).all():
            raise ValueError("Invalid latent coordinate")
        if not self.denominator:
            return {"status": "constant_sensor"}
        order = np.argsort(x, kind="stable")
        sides = {
            name: self.direction(x, seq)
            for name, seq in [("increasing", order), ("decreasing", order[::-1])]
        }
        lo = min(int(s["low_units"]) for s in sides.values())
        hi = min(int(s["high_units"]) for s in sides.values())
        return {
            "status": "fixed_coordinate",
            "directions": sides,
            "denominator": str(UNITS),
            "low_units": str(lo),
            "high_units": str(hi),
            "lower": max(0.0, math.nextafter(lo / UNITS, -math.inf)),
            "upper": 0.0 if not hi else min(1.0, math.nextafter(hi / UNITS, math.inf)),
            "exact_mapping_excluded": lo > 0,
        }
