"""Training-only secants centered at prominent extrema."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from . import landmarks


def _turns(t, observed, scale, onset):
    out = landmarks.compare(t, observed, observed, scale, onset=onset)
    if not out["informative"]:
        return []
    # Include the valleys separating the peaks. No special roles for a
    # particular output, elapsed time, or number of turns.
    y = out["direction"] * np.array(observed[onset:])
    peaks = find_peaks(y, prominence=out["prominence"])[0]
    troughs = [int(a + y[a:b].argmin()) for a, b in pairwise(peaks)]
    return [int(j + onset) for j in sorted([*peaks, *troughs])]


class Anchors:
    """Mean secant and height loss per target per event, in training units.

    Near a simple extremum of the true curve, a displacement of the
    predicted extremum is proportional to the local derivative error to
    first order. Symmetric differences avoid calculating predicted argmax
    during fitting. Flat peaks and missing extrema still need direct checks.
    """

    def __init__(self, problem, active, indices):
        height = []
        n = len(problem.t) - 1
        for i, r in enumerate(active):
            onset = problem.d["events"][r["trajectory_id"]]["onset"]
            for j, index in enumerate(indices):
                obs = r["targets"][problem.names[index]]
                pos = _turns(r["time"], obs, problem.std[index], onset)
                for k, idx in enumerate(pos):
                    prev = pos[k - 1] if k else onset
                    nxt = pos[k + 1] if k + 1 < len(pos) else n
                    radius = max(
                        1,
                        min(
                            int(np.ceil(0.015 * n)),
                            (idx - prev) // 2,
                            (nxt - idx) // 2,
                            idx - 1,
                        ),
                    )
                    if idx <= 1 or idx >= n:
                        continue
                    curvature = abs(
                        obs[idx - radius] + obs[idx + radius] - 2 * obs[idx]
                    ) / (radius**2 * problem.std[index])
                    window = max(2.0, 0.05 * n)
                    # Curvature regularization caps the influence of a flat top.
                    resolution = 0.1 / (window**2)
                    inv = curvature / (curvature**2 + resolution**2)
                    height.append(
                        (i, j, idx - 1, radius, np.sqrt(n / len(pos)), inv / window)
                    )
        if height:
            a = np.asarray(height)
            self.rows = tuple(a[:, :4].T.astype(int))
            self.weights = a[:, 4, None]
            self.time = a[:, 5]
        else:
            self.rows = None

    def block(self, residual, weights=None):
        if self.rows is None:
            return np.zeros((0, residual.shape[-1]))
        i, j, c, w = self.rows
        left = residual[i, c - w, j]
        right = residual[i, c + w, j]
        height = residual[i, c, j]
        sensitivity = self.time if weights is None else weights[j]
        secant = (right - left) * (sensitivity / (2 * w))[:, None]
        return np.vstack([self.weights * height, self.weights * secant])
