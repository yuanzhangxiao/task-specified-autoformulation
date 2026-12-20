"""Turn a signed peak check into explicit violations and one-sided gradients.

Within a time window W the peak has the required sign and defeats every
outside competitor if max_W f exceeds both max_{not W} f and max_all(-f),
where f is the predicted contrast divided by the signed observed peak.
No comparison with a different experiment is made at deployment.
"""

from __future__ import annotations

import numpy as np

from autoformalism.research.input_contrast_revision import POLICY


def _positive(rows):
    return np.where(rows[:, :1] > 0, rows, 0.0)


def _at(a, idx):
    return a[np.arange(len(idx)), idx]


class Violations:
    """Aggregate paired losses, retaining a separate check for every pair.

    The input to block has dimensions event, time, channel, value+tangents,
    in measured units. All reference quantities come from the fitting subset.
    """

    def __init__(self, rows, names, checks, *, reserve=0.1):
        if not 0 <= reserve < 1:
            raise ValueError("Invalid interior fraction")
        labels = {r["trajectory_id"]: j for j, r in enumerate(rows)}
        if (
            len(labels) != len(rows)
            or not rows
            or any(r["time"] != rows[0]["time"] for r in rows)
        ):
            raise ValueError("Need distinct events on the same fitting grid")
        self.n = len(rows)
        self.t = np.asarray(rows[0]["time"], float)
        self.labels = tuple(names)
        pairs = [p for p in checks if p["informative"]]
        self.count = len(pairs)
        if not pairs:
            return
        ia, ib, channel, start = zip(
            *[
                (
                    labels[r["on"]],
                    labels[r["off"]],
                    names.index(r["target"]),
                    r["start"],
                )
                for r in pairs
            ],
            strict=True,
        )
        self.ia, self.ib, self.j = map(np.asarray, (ia, ib, channel))
        self.keep = np.arange(len(self.t)) >= np.asarray(start)[:, None]
        self.n_time = np.sum(self.keep, axis=1)
        obs = np.stack([[q["targets"][k] for k in names] for q in rows], axis=0)
        y = obs[self.ia, self.j] - obs[self.ib, self.j]
        self.p = np.argmax(abs(y) * self.keep, axis=1)
        self.amplitude = _at(y, self.p)
        if not np.all(self.amplitude) or not np.allclose(
            self.amplitude, [p["observed"] for p in pairs], rtol=1e-12, atol=0.0
        ):
            raise ValueError("Observed intervention mismatches its measured peak")
        self.actual = y / self.amplitude[:, None]
        self.sq = np.sum(self.keep * self.actual**2, axis=1)
        bounds = np.asarray([p["shape"]["window"] for p in pairs], float)
        self.inside = (
            self.keep & (self.t >= bounds[:, 0, None]) & (self.t <= bounds[:, 1, None])
        )
        if not _at(self.inside, self.p).all():
            raise ValueError("Peak outside its declared window")
        self.outside = self.keep & ~self.inside
        self.tol = float(POLICY["max_relative_peak_error"])
        self.rms_tol = float(POLICY["max_relative_rmse"])
        rival = np.maximum(
            np.where(self.outside, self.actual, -np.inf),
            np.where(self.keep, -self.actual, -np.inf),
        ).max(axis=1)
        self.margin = reserve * np.minimum(self.tol, np.maximum(0.0, 1 - rival))
        self.band = (1 - reserve) * self.tol
        self.rmse = (1 - reserve) * self.rms_tol
        self.previous = np.asarray([p["adequate"] for p in pairs])
        self.resolved = np.asarray([p["resolved"] for p in pairs])
        self.off = np.arange(len(pairs))

    def block(self, values, *, weight=1.0, other=0.0):
        """Return nonnegative hinge residuals and piecewise analytic sensitivities."""
        if not self.count:
            return np.empty((0, values.shape[-1]))
        if values.shape[:3] != (self.n, len(self.t), len(self.labels)):
            raise ValueError("Mismatched predictions")
        pred = (
            values[self.ia, :, self.j, :] - values[self.ib, :, self.j, :]
        ) / self.amplitude[:, None, None]
        y = pred[:, :, 0]
        local = _at(pred, np.where(self.inside, y, -np.inf).argmax(axis=1))
        # Sign-reversing extremes anywhere matter, even inside the window.
        positive = np.where(self.outside, y, -np.inf)
        negative = np.where(self.keep, -y, -np.inf)
        index = np.maximum(positive, negative).argmax(axis=1)
        orientation = np.where(_at(positive, index) > _at(negative, index), 1.0, -1.0)
        rival = _at(pred, index) * orientation[:, None]
        win = rival - local
        win[:, 0] += self.margin
        large = local.copy()
        large[:, 0] -= 1 + self.band
        at_peak = _at(pred, self.p).copy()
        at_peak[:, 0] -= 1
        offset = np.sign(at_peak[:, :1]) * at_peak
        offset[:, 0] -= self.band
        diff = (y - self.actual) * self.keep
        r = np.sqrt(np.sum(diff**2, axis=1) / self.sq)
        rms = (
            np.einsum("it,itd->id", diff, pred)
            / (np.maximum(r, 1e-15) * self.sq)[:, None]
        )
        rms[:, 0] = r - self.rmse
        primary = np.where(self.previous, weight, other)[:, None]
        secondary = np.where(self.resolved, weight, other)[:, None]
        return _positive(
            np.vstack(
                [rms * primary, offset * primary, large * secondary, win * secondary]
            )
        )
