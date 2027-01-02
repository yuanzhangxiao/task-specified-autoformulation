"""Response landmarks and a margin against a competing excursion.

All locations come from one training subset. Both the numerical objective
and the later acceptance test see actual levels in training SD units.
"""

from __future__ import annotations

import numpy as np

from scripts.information_revision.intervals import Intervals
from scripts.information_revision.waveforms import Responses
from scripts.verification_feedback.decisions import ceiling

FLOOR = 0.01  # sqrt of the inherited absolute allowance in squared SD units
SAMPLES = 6


def landmarks(x: np.ndarray):
    """Upper, lower, final and two separate half-window excursions."""
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Need one finite nonempty training trajectory")
    half = (len(x) + 1) // 2
    right = min(half, len(x) - 1)
    return (
        x.argmax(),
        x.argmin(),
        len(x) - 1,
        abs(x[:half]).argmax(),
        right + abs(x[right:]).argmax(),
    )


def capture(actual, fitted):
    """Credit any comparable near-peak of the measured excursion.

    Averaging the times of two distinct maxima would create a fictitious
    instant. The set may include opposite lobes with comparable magnitudes.
    """
    k = int(abs(actual).argmax())
    h = int(abs(fitted).argmax())
    peak = float(abs(actual[k]))
    amplitude = abs(fitted[h])
    observable = peak > FLOOR
    near = abs(actual[h]) >= 0.8 * peak
    visible = amplitude > 0
    within = abs(peak - amplitude) <= max(FLOOR, 0.2 * peak)
    sign = actual[h] * fitted[h] > 0
    return {
        "informative": observable,
        "captured": bool(observable and near and within and sign),
        "signed_at_peak": bool(actual[k] * fitted[k] > 0),
        "own_direction": bool(actual[k] * fitted[h] > 0),
        "observed": float(actual[k]),
        "fitted": float(fitted[h]),
        "at_peak": float(fitted[k]),
        "sample": k + 1,
        "own_sample": h + 1 if visible else None,
        "offset": abs(h - k) if observable and visible else None,
    }


def lost(old, new) -> list[str]:
    """Hard protections operate on the rollout independently of optimization."""
    if old["design"] != new["design"]:
        raise ValueError("Different feature definitions")
    losses = []
    for i, (a, b) in enumerate(zip(old["rows"], new["rows"], strict=True)):
        if a["captured"] and not b["captured"]:
            losses.append("capture_" + str(i))
    if new["mse"] > ceiling(old["mse"]):
        losses.append("shape_regression")
    return losses


class Waves:
    """Apply one linear contrast map and one piecewise smooth order check."""

    def __init__(self, ev: Intervals):
        t = ev.t
        d = t.data
        self.shape = d.reference.shape
        n, steps = self.shape
        self.weight = d.mesh.weight[:, None]
        self.responses = Responses(ev, ev.pairs) if ev.pairs else None
        sizes = d.mesh.batch.sizes
        starts = np.r_[0, sizes.cumsum()[:-1]]
        if np.any(sizes < 1) or sizes.sum() != steps:
            raise ValueError("Misaligned training intervals")
        prepared = d.prior[:, starts]
        difference = (
            (d.reference - np.repeat(prepared, sizes, axis=1)) * self.weight
        ).ravel()
        self.left = np.arange(n * steps)
        records = []
        self.descriptions = []
        for j in range(n):
            for i, size in enumerate(sizes):
                self.descriptions.append(["level", j, i, int(size)])
                records.append((size, 1 / (n * len(sizes))))
        self.right = np.array([], dtype=int)
        if self.responses is not None:
            p = self.responses
            self.left = np.r_[self.left, p.output * steps + p.a]
            self.right = p.output * steps + p.b
            delta = (d.reference * self.weight).ravel()
            difference = np.r_[
                difference, delta[self.left[n * steps :]] - delta[self.right]
            ]
            idx = 0
            for pair in p.pairs:
                size = pair.stop - 1
                unit = p.scale[idx : idx + size]
                records.append((size, unit @ unit))
                self.descriptions.append(
                    ["pair", t.brief.y.index(pair.target), pair.a, pair.b, size]
                )
                idx += size
        self.truth = difference
        length = np.array([k for k, w in records])
        weights = np.array([w for k, w in records])
        self.slices = np.r_[0, length.cumsum()]
        self.multipliers = np.sqrt(weights / weights.sum() / SAMPLES)
        self.location = np.repeat(np.arange(len(records)), length)
        self.marks = np.array(
            [i + np.array(landmarks(self.truth[i:j])) for i, j in self.parts()]
        )
        self.dominant = np.array(
            [i + abs(self.truth[i:j]).argmax() for i, j in self.parts()]
        )
        top = self.truth[self.dominant]
        self.scale = np.sign(top)
        self.bonus = 0.5 * (abs(top)[self.location] - abs(self.truth))
        self.size = len(records) * SAMPLES

    def parts(self):
        return zip(self.slices[:-1], self.slices[1:], strict=True)

    def project(self, error):
        """Use errors in SD units, with an optional derivative dimension."""
        if error.shape[:2] != self.shape:
            raise ValueError("Training sample or target count changed")
        flat = error.reshape((-1, *error.shape[2:]))
        out = flat[self.left]
        if len(self.right):
            out[-len(self.right) :] -= flat[self.right]
        return out

    def linearize(self, e, j=None):
        """At a tie choose the earliest active inequality. Zero has slope zero."""
        error = self.project(e)
        fit = self.truth + error
        rival = abs(fit) + self.bonus
        i = np.array([a + rival[a:b].argmax() for a, b in self.parts()])
        gap = rival[i] - self.scale * fit[self.dominant]
        # One coordinate per contrast for dominant-lobe competition.
        value = np.column_stack((error[self.marks], np.maximum(0.0, gap)))
        res = (self.multipliers[:, None] * value).ravel()
        if j is None:
            return res, None
        jac = self.project(j)
        slope = (
            np.sign(fit[i])[:, None] * jac[i] - self.scale[:, None] * jac[self.dominant]
        )
        slope[gap <= 0] = 0
        raw = np.concatenate((jac[self.marks], slope[:, None, :]), axis=1)
        return res, (self.multipliers[:, None, None] * raw).reshape(self.size, -1)

    def report(self, t, levels):
        """Use the same measurement scale and features on the verified mesh."""
        if levels.shape != self.shape or not np.isfinite(levels).all():
            raise ValueError("Nonfinite or misaligned rollout")
        e = (levels - t.data.reference) * self.weight
        res, _ = self.linearize(e)
        fit = self.truth + self.project(e)
        rows = [capture(self.truth[a:b], fit[a:b]) for a, b in self.parts()]
        return {
            "design": self.descriptions,
            "mse": float(res @ res),
            "rows": rows,
            "captured": sum(r["captured"] for r in rows),
            "informative": sum(r["informative"] for r in rows),
        }
