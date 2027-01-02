"""Per-output level and response shape errors and set-valued peak timing."""

from __future__ import annotations

import numpy as np

from scripts.joint_admission import features

from .projections import mean_rows, square


def windows(waves: features.Waves) -> np.ndarray:
    """Allow the same-sign neighbours of *each* near-maximal excursion.

    The returned sign at a position specifies a locally valid direction.
    Never bridge two separated lobes or expand across a trace boundary.
    """
    y = waves.truth
    top = abs(y[waves.dominant])[waves.location]
    strong = (abs(y) >= 0.95 * top) & (top > features.FLOOR)
    keep = strong.copy()
    ok = (waves.location[1:] == waves.location[:-1]) & (y[:-1] * y[1:] > 0)
    keep[1:] |= strong[:-1] & ok
    keep[:-1] |= strong[1:] & ok
    return np.sign(y) * keep


def _pick(x: np.ndarray, w: features.Waves) -> np.ndarray:
    """Return each segment's earliest largest element, even for exact ties."""
    tops = np.maximum.reduceat(x, w.slices[:-1])
    return np.minimum.reduceat(
        np.where(x == tops[w.location], np.arange(len(x)), len(x)), w.slices[:-1]
    )


class Landmarks:
    """Keep maxima of absolute departures and of differences distinct."""

    def __init__(self, waves: features.Waves):
        self.w = waves
        self.window = windows(waves)
        self.parts = np.diff(waves.slices)
        self.groups = {}
        for label in ("level", "pair"):
            rows = [i for i, d in enumerate(waves.descriptions) if d[0] == label]
            if not rows:
                continue
            role = np.array([waves.descriptions[i][1] for i in rows])
            # Same weights as the parent's six landmark residuals, conditional
            # on projection kind and target. Missing contrasts have no score.
            weights = waves.multipliers[rows] ** 2
            mask = (np.unique(role)[:, None] == role) * weights
            self.groups[label] = (
                np.array(rows),
                mask / mask.sum(axis=1, keepdims=True),
            )

    def peaks(self, packed):
        w = self.w
        fitted = w.project(packed)
        fitted[:, 0] += w.truth
        peak = _pick(abs(fitted[:, 0]), w)
        amplitude = fitted[peak] * np.sign(fitted[peak, :1])
        discrepancy = amplitude.copy()
        discrepancy[:, 0] -= abs(w.truth[w.dominant])
        # Distance to winning with a correctly signed near-peak. Use zero
        # for uninformative traces. The final screen checks actual ties.
        aligned = fitted * self.window[:, None]
        inside = _pick(aligned[:, 0], w)
        gap = amplitude - aligned[inside]
        gap[(gap[:, 0] <= 0) | (abs(w.truth[w.dominant]) <= features.FLOOR)] = 0
        good = self.window[peak] * fitted[peak, 0] > 0
        return square(discrepancy), square(gap), good

    def scores(self, packed):
        w = self.w
        n = packed.shape[-1]
        error = w.project(packed)
        mse = mean_rows(square(error), self.parts)
        r, derivative = w.linearize(
            packed[:, :, 0], packed[:, :, 1:] if n > 1 else None
        )
        matrix = r[:, None] if n == 1 else np.column_stack((r, derivative))
        each = square(matrix).reshape((-1, features.SAMPLES, n)).sum(axis=1)
        shape = each / (w.multipliers**2 * features.SAMPLES)[:, None]
        yield "shape", each.sum(axis=0, keepdims=True)
        peak, _, _ = self.peaks(packed)
        for group, (idx, weights) in self.groups.items():
            yield group + "_shape", weights @ shape[idx]
            yield group + "_peak", weights @ peak[idx]
            if group == "pair":
                yield "response", weights @ mse[idx]
                yield "pair_error", mse[idx]
        yield "peak_error", peak

    def successful(self, packed, report):
        """An accurate time also needs a previously captured magnitude."""
        _, _, good = self.peaks(packed)
        return good & np.array([row["captured"] for row in report["rows"]])
