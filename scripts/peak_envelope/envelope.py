"""Signed peak envelopes on observed grids.

For a peak i in [l,r], cap each sample j by the largest measured value at
least as far from i. Endpoints cannot exceed the measured endpoints. Hit the
measured peak value at i. These simple linear inequalities keep the height
and protect the location without differentiating predicted peak indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from scripts.shape_response import landmarks


@dataclass(frozen=True)
class Arc:
    start: int
    index: int
    stop: int
    sign: int
    cap: np.ndarray

    @classmethod
    def create(cls, t, y, start, index, stop, sign):
        """Build the tightest distance-monotone majorant on irregular clocks."""
        t = np.asarray(t, float)
        y = np.asarray(y, float)
        if (
            t.ndim != 1
            or t.shape != y.shape
            or not 0 <= start < index < stop < t.size
            or sign not in (-1, 1)
            or not np.isfinite([t, y]).all()
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError(
                "Need a bracketing pair, a direction and an ordered time grid"
            )
        distance = np.abs(t[start : stop + 1] - t[index])
        v = sign * y[start : stop + 1]
        if v[index - start] != v.max() or v.max() <= max(v[0], v[-1]):
            raise ValueError("Center is not a bracketed extremum")
        order = np.argsort(distance, kind="stable")
        # Equal distances use the same cap even when the two sides differ.
        tail = np.maximum.accumulate(v[order][::-1])[::-1]
        cap = tail[np.searchsorted(distance[order], distance)]
        cap[0], cap[-1] = v[0], v[-1]
        return cls(int(start), int(index), int(stop), int(sign), cap)

    @property
    def center(self):
        return self.index - self.start

    def residual(self, values):
        """Signed correction at center and positive upper-bound violations."""
        v = self.sign * np.asarray(values)[self.start : self.stop + 1] - self.cap
        r = np.maximum(v, 0.0)
        r[self.center] = v[self.center]
        return r

    def distance(self, values):
        """Exact sup-norm distance to this single envelope."""
        return float(np.abs(self.residual(values)).max())

    def clearance(self, t, window, threshold):
        """Sufficient open radius for an in-window, resolved local extremum."""
        if window < 0 or threshold < 0:
            raise ValueError("Need nonnegative window and prominence")
        dt = np.asarray(t)[self.start : self.stop + 1] - t[self.index]
        far = self.cap[abs(dt) > window]
        level = self.cap[self.center]
        gap = float(level - far.max()) if far.size else float("inf")
        prominence = level - max(self.cap[0], self.cap[-1])
        return max(0.0, float(min(gap, prominence - threshold)) / 2)


def locate(time, values, scale, onset=0):
    """Return peak arcs and the opposite excursions between successive peaks."""
    check = landmarks.compare(time, values, values, scale, onset=onset)
    if not check["informative"]:
        return []
    sign = check["direction"]
    y = sign * np.asarray(values)
    peaks = onset + find_peaks(y[onset:], prominence=check["prominence"])[0]
    if not len(peaks):
        return []
    dividers = [
        int(a + np.argmin(y[a : b + 1]))
        for a, b in pairwise([onset, *peaks, len(y) - 1])
    ]
    out = [
        Arc.create(time, values, a, m, b, sign)
        for m, (a, b) in zip(peaks, pairwise(dividers), strict=True)
    ]
    out.extend(
        Arc.create(time, values, a, m, b, -sign)
        for m, (a, b) in zip(dividers[1:-1], pairwise(peaks), strict=True)
    )
    return sorted(out, key=lambda a: a.index)


class Bank:
    """Compile a column operator for each available output over all events."""

    def __init__(self, rows, target, scale):
        self.target = target
        if len({tuple(r["time"]) for r in rows}) != 1:
            raise ValueError("Need one common integration grid")
        self.items = []
        group = []
        for i, row in enumerate(rows):
            arcs = locate(row["time"], row["targets"][target], scale)
            for arc in arcs:
                self.items.append((i, arc))
                group.append(len(arcs))
        self.address = None
        if not self.items:
            return
        event = []
        pos = []
        gain = []
        cap = []
        centers = []
        for (i, arc), n in zip(self.items, group, strict=True):
            size = arc.cap.size
            centers.append(len(pos) + arc.center)
            event.extend([i] * size)
            pos.extend(range(arc.start, arc.stop + 1))
            # Half mass to height and half to shape. Absolute units are
            # removed separately for each normalized block of residuals.
            weight = np.full(size, 1.0 / np.sqrt(n * (size - 1)))
            weight[arc.center] = 1.0 / np.sqrt(n)
            gain.extend(arc.sign * weight / scale)
            cap.extend(arc.cap * weight / scale)
        self.address = (np.asarray(event), np.asarray(pos))
        self.gain = np.array(gain)[:, None]
        self.cap = np.array(cap)
        self.centers = np.array(centers)

    def block(self, state):
        """Return a residual and exact piecewise derivatives, one event batch."""
        if self.address is None:
            return np.empty((0, state.shape[-1]))
        v = state[self.address] * self.gain
        v[:, 0] -= self.cap
        active = v[:, 0] > 0
        active[self.centers] = True
        v[~active] = 0.0
        return v
