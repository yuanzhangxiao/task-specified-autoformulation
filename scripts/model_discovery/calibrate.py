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
    training_mse: float | None
    scaled_mse: float
    pivot: tuple[float, float, float]
    nearly_constant: bool

    def predict(self, x: np.ndarray) -> np.ndarray:
        x0, y0, c = self.pivot
        result = y0 + ((x - x0) * self.gain + c)
        if not np.isfinite(result).all():
            raise ArithmeticError("Unrepresentable prediction")
        return result


def reported(v: float, unit: float) -> float | None:
    """Keep a dimensionless score if the associated squared units overflow."""
    value = float(v) * float(unit) * float(unit)
    return value if np.isfinite(value) and (value or not v) else None


def near_constant(x: np.ndarray) -> bool:
    return bool(np.ptp(x) <= 128 * np.finfo(float).eps * float(np.max(abs(x))))


def centered(x: np.ndarray, w: np.ndarray, origin: bool = False):
    """Shift before taking the mean. Scale before squaring."""
    base = 0.0 if origin else float(x[0])
    z = x - base
    scale = float(np.max(abs(z))) or 1.0
    if not np.isfinite(scale):
        raise ArithmeticError("Nonfinite spread")
    z = z / scale
    center = 0.0 if origin else float(np.average(z, weights=w))
    return base, center, scale, z - center


def estimate(k: str, x: np.ndarray, y: np.ndarray, w: np.ndarray, origin: bool) -> Map:
    """Weighted least squares with a shared target scale for all competitors."""
    if (
        not len(x)
        or not (x.shape == y.shape == w.shape)
        or not np.all(w > 0)
        or any(not np.isfinite(a).all() for a in [x, y, w])
    ):
        raise ValueError("Need aligned training measurements")
    x0, mx, sx, u = centered(x, w, origin)
    y0, my, sy, v = centered(y, w, origin)
    den = float(np.sum(w * u * u))
    if not den:
        a, status = 0.0, "no_excitation"
    else:
        a, status = float(np.sum(w * u * v)) / den, "estimated"
        if origin and a <= 0:
            a, status = 0.0, "zero_boundary"
    gain = a * sy / sx
    c = sy * (my - a * mx)
    offset = (y0 - gain * x0) + c
    loss = float(np.average((v - a * u) ** 2, weights=w))
    if not np.isfinite([gain, offset, c, loss]).all() or (a and not gain):
        raise ArithmeticError("Unstable calibration")
    return Map(
        k, gain, offset, status, reported(loss, sy), loss, (x0, y0, c), near_constant(x)
    )


def choose(fits: list[Map]) -> tuple[Map, list[str]]:
    """Keep the primary minimizer. Expose every roundoff-level alternative."""
    winner = min(fits, key=lambda m: (m.scaled_mse, m.coordinate))
    tol = 128 * np.finfo(float).eps * max(1.0, winner.scaled_mse)
    return winner, [
        m.coordinate for m in fits if m.scaled_mse <= winner.scaled_mse + tol
    ]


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

    def divisor(self, y: np.ndarray) -> tuple[float, float]:
        if y.shape != self.weight.shape or not np.all(np.isfinite(y)):
            raise ValueError("Bad sensor coverage")
        _, _, scale, v = centered(y, self.weight)
        return scale, float(np.average(v * v, weights=self.weight))

    def variance(self, y: np.ndarray) -> float | None:
        scale, v = self.divisor(y)
        return reported(v, scale)

    def score(self, y: np.ndarray, p: np.ndarray) -> dict:
        scale, variance = self.divisor(y)
        if p.shape != y.shape or not np.isfinite(p).all() or not variance > 0:
            raise ValueError("No identifiable normalized score")
        errors = ((y - p) / scale) ** 2 / variance
        if not np.isfinite(errors).all():
            raise ArithmeticError("Unrepresentable normalized loss")
        per = [float(v.mean()) for v in np.split(errors, np.cumsum(self.lengths)[:-1])]
        return {"nmse": float(np.mean(per)), "per_event": per}

    def sensitivity(
        self, y: np.ndarray, pool: dict[str, np.ndarray], folds: list[dict]
    ) -> dict:
        """Only a range for ambiguity. Never use omitted errors to choose."""
        low = high = gap = 0.0
        scale, variance = self.divisor(y)
        n = 0
        for row in folds:
            names = row["tied"]
            n += int(len(names) > 1)
            omitted = self.group == self.groups[row["omitted"][0]]
            values = np.array([pool[k][omitted] for k in names])
            cost = (((values - y[omitted]) / scale) ** 2 / variance) @ self.weight[
                omitted
            ]
            low += float(np.min(cost))
            high += float(np.max(cost))
            gap = max(
                gap, float(np.max(np.ptp(values, axis=0)) / scale / np.sqrt(variance))
            )
        return {
            "groups_with_ties": n,
            "min_nmse": low / len(self.groups),
            "max_nmse": high / len(self.groups),
            "max_prediction_gap_sd": gap,
        }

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
        if not self.divisor(y)[1]:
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
            winner, tied = choose(fits)
            for m in fits:
                pool[m.coordinate][drop] = m.predict(signals[m.coordinate][drop])
            out[drop] = pool[winner.coordinate][drop]
            folds.append(
                {
                    "omitted": [i for i, g in enumerate(self.groups) if g == name],
                    "selected": winner.coordinate,
                    "tied": tied,
                    "models": {m.coordinate: asdict(m) for m in fits},
                }
            )
        return {
            "status": "estimated",
            "origin": origin,
            "folds": folds,
            "sensitivity": self.sensitivity(y, pool, folds),
            "near_constant_sensor": near_constant(y),
            "orientations": sorted(
                {int(np.sign(a["models"][a["selected"]]["gain"])) for a in folds}
            ),
            "selection_counts": dict(Counter(f["selected"] for f in folds)),
            "fixed": {
                k: self.score(y, p)
                | {"all_events": asdict(estimate(k, signals[k], y, w, origin))}
                for k, p in pool.items()
            },
            "prediction": out.tolist(),
            **self.score(y, out),
        }
