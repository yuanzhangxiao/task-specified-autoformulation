"""Verified exclusion of shared decay rates using the unforced insulin tail."""

from __future__ import annotations

from fractions import Fraction
from math import isfinite

import numpy as np
from scipy.signal import lfilter


class TailBound:
    """Allow any baseline and two exponentials, including a repeated root.

    At equally spaced times after all pulses, a prediction p must obey
    p[j+2] - (a+b)p[j+1] + ab p[j] = constant.  Any zero-sum multiplier
    of this recurrence gives an exact contrast even with free initial states.
    """

    def __init__(self, observed, norm_limit: float):
        self.y = np.asarray(observed, dtype=float)
        if (
            self.y.ndim != 1
            or not 5 <= self.y.size <= 4096
            or not np.isfinite(self.y).all()
            or not isfinite(norm_limit)
            or norm_limit <= 0
        ):
            raise ValueError(
                "Expected finite aligned readings and a positive norm limit"
            )
        parts = [float(v).as_integer_ratio() for v in self.y]
        self.scale = max(d for _, d in parts)
        self.raw = tuple(n * (self.scale // d) for n, d in parts)
        self.limit = Fraction(norm_limit) ** 2 * self.scale**2

    def _witness(self, a: float, b: float) -> list[int] | None:
        """Suggest a direction by least squares. Only the exact check is trusted."""
        size = len(self.y)
        # A triangular basis also works at a=b, a=b=1 and a=b=0.
        modes = lfilter([1], [1, -a - b, a * b], np.eye(size, 2), axis=0)
        basis = np.column_stack([modes, np.ones(size)])
        residual = self.y - basis @ np.linalg.lstsq(basis, self.y, rcond=None)[0]
        w = lfilter([1], [1, -a - b, a * b], residual[::-1])[::-1][2:]
        w -= w.mean()
        peak = max(abs(w))
        if not 0 < peak < np.inf:
            return None
        result = [round(float(t)) for t in w / peak * 2**42]
        result[-1] -= sum(result)
        return result

    def excludes(self, x0: float, x1: float, y0: float, y1: float) -> bool:
        """Prove the norm exceeds the limit everywhere in a closed multiplier box."""
        if not (0 <= x0 <= x1 <= 1 and 0 <= y0 <= y1 <= 1):
            raise ValueError("Expected ordered unit intervals")
        w = self._witness((x0 + x1) / 2, (y0 + y1) / 2)
        if not w:
            return False
        # The contrast vector is bilinear in a,b. Every point is a convex
        # combination of the four corners. A common signed strict separation
        # survives by the triangle inequality. Never square away its sign.
        pad = [0, 0, *w, 0, 0]
        for a in (x0, x1):
            for b in (y0, y1):
                an, ad = a.as_integer_ratio()
                bn, bd = b.as_integer_ratio()
                c0, c1, c2 = ad * bd, an * bd + ad * bn, an * bn
                dot = norm = 0
                for j, v in enumerate(self.raw):
                    c = c0 * pad[j] - c1 * pad[j + 1] + c2 * pad[j + 2]
                    dot += c * v
                    norm += c * c
                if (
                    dot <= 0
                    or dot**2 * self.limit.denominator <= norm * self.limit.numerator
                ):
                    return False
        return True
