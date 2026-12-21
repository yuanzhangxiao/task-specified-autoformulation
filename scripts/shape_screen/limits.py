"""Choose a single new coefficient under linearized response constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import diagnose


def clip(gains, error, response):
    """Minimize the original one-dimensional quadratics in the feasible interval.

    For column v and old residual e, the response can be no worse when
    g^2 v'v - 2 g v'e <= 0. This gives the interval between zero and
    2 v'e / v'v. A zero column imposes no restriction. All intervals
    contain zero, so clipping successively intersects them exactly.
    """
    g = np.asarray(gains, float)
    e = np.asarray(error, float)
    v = np.asarray(response, float)
    if (
        e.ndim != 1
        or g.ndim != 1
        or not e.size
        or v.shape != (e.size, g.size)
        or not all(np.isfinite(w).all() for w in (g, e, v))
    ):
        raise ValueError("Invalid response coordinates")
    # Scale each column before squaring to avoid cancellation by underflow.
    width = np.max(abs(v), axis=0)
    active = width > 0
    result = g.copy()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        unit = v[:, active] / width[active]
        bound = 2 * (unit.T @ e) / np.sum(unit**2, axis=0) / width[active]
        result[active] = np.clip(g[active], np.minimum(0, bound), np.maximum(0, bound))
    return result


@dataclass(frozen=True)
class Pair:
    """Positions of the two training events, affected output and time indices."""

    on: int
    off: int
    target: int
    start: int
    peak: int

    def constrain(self, gains, errors, responses):
        a, b, k = self.on, self.off, self.target
        diff = errors[a][:, k] - errors[b][:, k]
        change = responses[a][:, k] - responses[b][:, k]
        g = clip(gains, diff[self.start :], change[self.start :])
        return clip(g, diff[[self.peak]], change[[self.peak]])


def resolve(rows, targets, records):
    """Recover constraints only from informative, adequate mandatory contrasts."""
    positions = {row["trajectory_id"]: i for i, row in enumerate(rows)}
    if len(rows) != len(positions):
        raise ValueError("Repeated training event")
    out = []
    for item in records:
        if not (item["mandatory"] and item["adequate"] and item["informative"]):
            continue
        a, b = (positions[item[key]] for key in ("on", "off"))
        i, name = item["start"], item["target"]
        if a == b or not np.array_equal(rows[a]["time"], rows[b]["time"]) or i < 0:
            raise ValueError("Incompatible pair")
        truth = np.subtract(rows[a]["targets"][name], rows[b]["targets"][name])
        j = i + int(np.argmax(abs(truth[i:])))
        if rows[a]["time"][j] != item["peak_time"] or truth[j] != item["observed"]:
            raise ValueError("Unmatched extremum")
        out.append(Pair(a, b, targets.index(name), i, j))
    return out


def nominate(errors, responses, sd, pairs):
    """Fit each term on the other events, then require a feasible full-data gain.

    No bound involving an omitted event is used when fitting that fold.
    The parent, eligible pairs and scale are fixed by the training analysis.
    """
    if len(errors) < 3 or len(errors) != len(responses):
        raise ValueError("Unmatched training events")
    if not np.isfinite(sd).all() or np.any(np.asarray(sd) <= 0):
        raise ValueError("Invalid training scale")
    r = [diagnose._weight([a[:, :, None]], sd).ravel() for a in errors]
    v = [diagnose._weight([a], sd) for a in responses]
    numer = [x.T @ y for x, y in zip(v, r, strict=True)]
    denom = [np.sum(x**2, axis=0) for x in v]

    def optimum(omit=None):
        n = sum(value for i, value in enumerate(numer) if i != omit)
        d = sum(value for i, value in enumerate(denom) if i != omit)
        original = np.divide(n, d, out=np.zeros_like(n), where=d > 0)
        g = original.copy()
        for pair in pairs:
            if omit not in (pair.on, pair.off):
                g = pair.constrain(g, errors, responses)
        return g, original

    gains, original = optimum()
    losses = []
    for i, (x, y) in enumerate(zip(v, r, strict=True)):
        g, _ = optimum(i)
        losses.append(np.sum((y[:, None] - x * g) ** 2, axis=0))
    scores = np.mean(losses, axis=0)
    if not np.isfinite(scores + gains + original).all():
        raise ArithmeticError("Unresolved local comparison")
    active = np.flatnonzero(gains != 0)
    report = {
        "directions": len(gains),
        "blocked": int(np.sum((gains == 0) & (original != 0))),
        "shortened": int(np.sum((gains != 0) & (gains != original))),
    }
    if not len(active):
        return report | {"index": None}
    i = int(active[np.argmin(scores[active])])
    return report | {
        "index": i,
        "gain": float(gains[i]),
        "unrestricted": float(original[i]),
        "residual_score": float(scores[i]),
    }
