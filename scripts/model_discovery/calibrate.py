"""Calibrate a single frozen coordinate to an extra observation on other events."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Map:
    coordinate: str
    gain: float
    offset: float
    status: str
    training_mse: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.gain * x + self.offset


def estimate(k: str, x: np.ndarray, y: np.ndarray, w: np.ndarray, origin: bool) -> Map:
    """Weighted least squares. A boundary optimum is not a positive stock scale."""
    if not len(x) or not (x.shape == y.shape == w.shape) or not np.all(w > 0):
        raise ValueError("Need aligned training measurements")
    x0 = 0.0 if origin else float(np.average(x, weights=w))
    y0 = 0.0 if origin else float(np.average(y, weights=w))
    u = x - x0
    scale = float(np.max(np.abs(u)))
    if scale == 0.0 or (not origin and np.ptp(x) == 0):
        gain, status = 0.0, "no_excitation"
    else:
        a = u / scale
        gain = float(np.sum(w * a * (y - y0)) / np.sum(w * a * a)) / scale
        status = "estimated"
        if origin and gain <= 0.0:
            gain, status = 0.0, "zero_boundary"
    offset = y0 - gain * x0
    mse = float(np.average(np.square(y - (gain * x + offset)), weights=w))
    if not np.isfinite([gain, offset, mse]).all():
        raise ValueError("Unstable calibration")
    return Map(k, gain, offset, status, mse)


@dataclass(frozen=True)
class Events:
    """Flat arrays use observation order within event. All events weigh equally."""

    lengths: tuple[int, ...]
    groups: tuple[str, ...]
    group: np.ndarray
    weight: np.ndarray

    @classmethod
    def build(cls, lengths, groups) -> Events:
        ns = tuple(map(int, lengths))
        labels = tuple(groups)
        if (
            not ns
            or len(ns) != len(labels)
            or min(ns) < 1
            or not all(isinstance(k, str) and k for k in labels)
        ):
            raise ValueError("Invalid event partition")
        return cls(ns, labels, np.repeat(labels, ns), np.repeat(1.0 / np.array(ns), ns))

    def variance(self, y: np.ndarray) -> float:
        if y.shape != self.weight.shape or not np.all(np.isfinite(y)):
            raise ValueError("Bad sensor coverage")
        if np.ptp(y) == 0:
            return 0.0
        mean = np.average(y, weights=self.weight)
        return float(np.average((y - mean) ** 2, weights=self.weight))

    def score(self, y: np.ndarray, p: np.ndarray) -> dict:
        variance = self.variance(y)
        if p.shape != y.shape or not np.isfinite(p).all() or not variance > 0:
            raise ValueError("No identifiable normalized score")
        errors = (y - p) ** 2 / variance
        per = [float(v.mean()) for v in np.split(errors, np.cumsum(self.lengths)[:-1])]
        return {"nmse": float(np.mean(per)), "per_event": per}

    def compare(
        self, y: np.ndarray, signals: dict[str, np.ndarray], *, origin: bool = False
    ) -> dict:
        """Leave out an entire design group before choosing a coordinate or map."""
        if not signals:
            return {"status": "no_coordinate"}
        if any(
            x.shape != self.weight.shape or not np.all(np.isfinite(x))
            for x in signals.values()
        ):
            raise ValueError("Incomplete coordinate trajectory")
        if not self.variance(y):
            return {"status": "constant_sensor"}
        if len(set(self.groups)) < 2:
            return {"status": "no_independent_group"}
        w = self.weight
        pool = {k: np.empty_like(y, dtype=float) for k in signals}
        out = np.empty_like(y, dtype=float)
        folds = []
        for name in sorted(set(self.groups)):
            drop = self.group == name
            keep = ~drop
            fits = [
                estimate(k, x[keep], y[keep], w[keep], origin)
                for k, x in sorted(signals.items())
            ]
            winner = min(fits, key=lambda f: (f.training_mse, f.coordinate))
            for m in fits:
                pool[m.coordinate][drop] = m.predict(signals[m.coordinate][drop])
            out[drop] = pool[winner.coordinate][drop]
            folds.append(
                {
                    "omitted": [i for i, g in enumerate(self.groups) if g == name],
                    "selected": winner.coordinate,
                    "models": {m.coordinate: asdict(m) for m in fits},
                }
            )
        return {
            "status": "estimated",
            "origin": origin,
            "folds": folds,
            "selection_counts": dict(Counter(f["selected"] for f in folds)),
            "fixed": {
                k: self.score(y, p)
                | {"all_events": asdict(estimate(k, signals[k], y, w, origin))}
                for k, p in pool.items()
            },
            "prediction": out.tolist(),
            **self.score(y, out),
        }
