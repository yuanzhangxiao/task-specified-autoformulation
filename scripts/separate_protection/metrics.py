"""Build one set of component limits for optimization and selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import features, fit
from scripts.robust_transfer.solver import tolerance
from scripts.verification_feedback.decisions import ceiling

from .landmarks import Landmarks
from .projections import Layout


def band(name: str, value: float) -> float:
    """Use fixed inherited tie widths. Do not relax mean or aggregate shape."""
    if not np.isfinite(value) or value < 0:
        raise ValueError("Bad anchor")
    if name in {"shape", "nmse"}:
        return 1e-10 * max(1.0, value)
    if name in {"event", "pair_error", "peak_error"} or name.startswith("match_"):
        return ceiling(value) - value
    return tolerance(value)


def error(t, predictions):
    if (
        predictions.shape != t.data.reference.shape
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Invalid training curves")
    return (predictions - t.data.reference) * t.data.mesh.weight[:, None]


def _entries(layout, marks, packed):
    yield from layout.scores(packed)
    yield from marks.scores(packed)


def _silent(layout, packed, signal):
    """Track newly visible effects where exactly matched data were quiet."""
    out = {}
    for axis in layout.axes:

        def peaks(x, a=axis):
            diff = x[:, a.left] - x[:, a.right]
            offsets = np.r_[0, a.lengths.cumsum()[:-1]]
            return np.maximum.reduceat(abs(diff), offsets, axis=1)

        out[axis.role] = (peaks(signal) <= features.FLOOR) & (
            peaks(signal + packed[:, :, 0]) <= features.FLOOR
        )
    return out


@dataclass(frozen=True)
class Anchor:
    """No trial can modify the reference training coordinates or margins."""

    ev: Intervals
    layout: Layout
    marks: Landmarks
    names: list[str]
    scores: np.ndarray
    guide: np.ndarray
    limits: np.ndarray
    timely: np.ndarray
    quiet: dict[str, np.ndarray]
    captures: dict

    @classmethod
    def build(cls, ev: Intervals, predictions: np.ndarray) -> Anchor:
        if ev.impossible or not ev.pairs or ev.errors or ev.t.noisy:
            raise ValueError("Require supported clean intervention evidence")
        layout = Layout(ev)
        w = features.Waves(ev)
        marks = Landmarks(w)
        x = error(ev.t, predictions)[:, :, None]
        captures = w.report(ev.t, predictions)
        names, values, guides, limits = [], [], [], []
        for key, chunk in _entries(layout, marks, x):
            for i, (v,) in enumerate(chunk):
                extra = band(key, v)
                names.append(f"{key}/{i}")
                values.append(v)
                limits.append(v + extra)
                guides.append(v + 0.5 * extra)
        if not np.isclose(
            captures["mse"], values[names.index("shape/0")], atol=1e-14, rtol=1e-12
        ):
            raise ArithmeticError("Unmatched shape")
        return cls(
            ev,
            layout,
            marks,
            names,
            np.array(values),
            np.array(guides),
            np.array(limits),
            marks.successful(x, captures),
            _silent(layout, x, ev.t.data.reference * w.weight),
            captures,
        )

    @property
    def width(self):
        return len(self.names) + int(self.timely.sum())

    def linearize(self, e: np.ndarray, j: np.ndarray):
        """RMS excesses plus timing losses on the previously captured peaks."""
        pack = np.concatenate((e[:, :, None], j), axis=2)
        z = np.vstack([v for _, v in _entries(self.layout, self.marks, pack)])
        r, grad = fit.excess(z[:, 0], z[:, 1:], self.guide)
        if self.timely.any():
            _, gap, _ = self.marks.peaks(pack)
            q = gap[self.timely]
            active = q[:, 0] > 0
            d = np.sqrt(q[:, 0])
            g = np.zeros_like(q[:, 1:])
            g[active] = q[active, 1:] / d[active, None]
            return np.r_[r, d], np.vstack([grad, g])
        return r, grad

    def describe(self):
        return {
            "names": self.names,
            "values": self.scores.tolist(),
            "limits": self.limits.tolist(),
            "timely": np.flatnonzero(self.timely).tolist(),
            "quiet": {k: v.tolist() for k, v in self.quiet.items()},
            "axes": {v.role: list(v.pairs) for v in self.layout.axes},
            "captures": self.captures,
        }

    def inspect(self, predictions: np.ndarray, captures: dict):
        """Check actual peak winners, quiet pairs and each individual loss."""
        if captures["design"] != self.captures["design"]:
            raise ValueError("Different response design")
        t, waves = self.ev.t, self.marks.w
        packed = error(t, predictions)[:, :, None]
        data = np.vstack([v for _, v in _entries(self.layout, self.marks, packed)])
        scores = data[:, 0]
        if not np.isfinite(scores).all() or np.any(scores < 0):
            raise ArithmeticError("Invalid split score")
        bad = [self.names[i] for i in np.flatnonzero(scores > self.limits)]
        lost = self.timely & ~self.marks.successful(packed, captures)
        bad.extend(f"time/{i}" for i in np.flatnonzero(lost))
        quiet = _silent(self.layout, packed, t.data.reference * waves.weight)
        for role, old in self.quiet.items():
            bad.extend(
                f"quiet_{role}/{i}/{j}" for i, j in np.argwhere(old & ~quiet[role])
            )
        return scores.tolist(), bad
