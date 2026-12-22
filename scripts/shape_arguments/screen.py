"""Rank possible arguments using observed interval responses.

The selector receives source columns, an observed response, adjustable linear
columns and weights. No equation identifiers or provider metadata are required.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from scripts.open_expansion import formula

from . import operations

MONOMIALS = ("X", "Y", "X**2", "Y**2", "X*Y")
SUM = "A*X+B*Y"
PRODUCT = "A*X*Y"
INTERACTION = "A*X+B*Y+C*X*Y"
RATIOS = ("A*X/(1+B**2*Y**2)", "A*Y/(1+B**2*X**2)")
TEMPLATES = (
    *("A*" + a for a in MONOMIALS),
    *("A*" + a + "+B*" + b for a, b in combinations(MONOMIALS, 2)),
    INTERACTION,
    *RATIOS,
)
FIXED = (SUM, PRODUCT)
SCALES = (0.75, 1.5, 3.0, 5.0)
C_VALUES = (0.5, 2.0, -0.5, -2.0)


@dataclass(frozen=True)
class Evidence:
    """Weighted partial regression on rows with a common adjustment space."""

    coordinates: dict[str, np.ndarray]
    weight: np.ndarray
    basis: np.ndarray
    residual: np.ndarray
    informative: bool
    quadrature: np.ndarray | None

    @classmethod
    def make(
        cls,
        coordinates: dict[str, np.ndarray],
        response: np.ndarray,
        nuisance: np.ndarray,
        weight: np.ndarray,
        quadrature: np.ndarray | None = None,
    ) -> Evidence:
        """Remove all adjustable linear columns, with rank-deficiency allowed."""
        y, n, w = (np.asarray(a, float) for a in (response, nuisance, weight))
        coords = {k: np.asarray(v, float) for k, v in coordinates.items()}
        size = y.size
        if quadrature is not None:
            quadrature = np.asarray(quadrature, float)
            if (
                quadrature.ndim != 2
                or len(quadrature) != size
                or not np.all(quadrature >= 0)
                or not np.allclose(quadrature.sum(axis=1), 1)
            ):
                raise ValueError("Expected normalized interval weights")
            size = quadrature.size
        if (
            y.ndim != 1
            or not y.size
            or w.shape != y.shape
            or n.ndim != 2
            or n.shape[0] != y.size
            or len(coords) < 2
            or np.any(w <= 0)
            or any(v.shape != (size,) for v in coords.values())
            or not all(np.isfinite(v).all() for v in [*coords.values(), y, n, w])
        ):
            raise ValueError("Expected aligned finite responses, weights and drivers")
        a = w[:, None] * n
        norms = np.linalg.norm(a, axis=0)
        u, s, _ = np.linalg.svd(
            a / np.where(norms > 0, norms, 1.0), full_matrices=False
        )
        q = u[:, s > 1e-12 * s.max(initial=0.0)]
        target = w * y
        r = target - q @ (q.T @ target)
        mag = np.linalg.norm(r)
        ok = bool(mag > 1e-11 * np.linalg.norm(target))
        return cls(coords, w, q, r / mag if ok else np.zeros_like(r), ok, quadrature)

    def scores(self, values: np.ndarray) -> np.ndarray:
        """Fraction of residual sum of squares explained by one signed gain."""
        values = np.asarray(values, float)
        if self.quadrature is not None:
            if values.ndim != 2 or values.shape[1] != self.quadrature.size:
                raise ValueError("Mismatched quadrature nodes")
            values = np.einsum(
                "ijk,jk->ij",
                values.reshape(len(values), *self.quadrature.shape),
                self.quadrature,
            )
        if values.ndim != 2 or values.shape[1:] != self.weight.shape:
            raise ValueError("A probe must cover each observation")
        v = values * self.weight
        mag = np.einsum("ij,ij->i", v, v)
        v -= (v @ self.basis) @ self.basis.T
        denom = np.einsum("ij,ij->i", v, v)
        good = (denom > 1e-20 * mag) & self.informative
        out = np.full(len(v), -1.0)
        out[good] = np.minimum(1.0, (v[good] @ self.residual) ** 2 / denom[good])
        return out


def _fraction(r: np.ndarray) -> np.ndarray:
    """Mean fractional location under an exponential kernel on a linear segment."""
    out = np.empty_like(r, dtype=float)
    little = np.abs(r) < 1e-3
    x = r[little]
    out[little] = 0.5 + x / 12 - x**3 / 720
    x = r[~little]
    out[~little] = -1 / np.expm1(-x) - 1 / x
    return out


def intervals(rows: list[dict], target: str, slots: dict, decay: float) -> Evidence:
    """Transform a forced scalar equation to training-only interval evidence.

    The decay-weighted mean location is exact for linearly interpolated raw
    inputs. For nonlinear probes, average the effect at three locations within
    each interval. Give each event equal weight for its change errors.
    """
    if not rows or len(slots) < 2 or not np.isfinite(decay) or decay < 0:
        raise ValueError("Expected a stable scalar parent and at least two inputs")
    names = tuple(slots)
    means, changes, weights = [], [], []
    nodes, kernels = [], []
    grid, w = np.polynomial.legendre.leggauss(3)
    f = (grid + 1) / 2
    for row in rows:
        time = np.asarray(row["time"], float)
        obs = np.asarray(row["targets"][target], float)
        inputs = np.asarray([row["inputs"][k] for k in names], float)
        dt = np.diff(time)
        if (
            time.ndim != 1
            or time.shape != obs.shape
            or dt.size < 1
            or np.any(dt <= 0)
            or not np.isfinite(time).all()
            or inputs.shape != (len(names), len(time))
        ):
            raise ValueError("Expected strictly increasing matched samples")
        r = decay * dt
        mass = -np.expm1(-r) / decay if decay else dt
        means.append(inputs[:, :-1] + np.diff(inputs, axis=1) * _fraction(r))
        # Use the exponential kernel for each trial, including uneven intervals.
        # Change variables to its inverse CDF for very long decays.
        z = np.broadcast_to(f, (len(r), len(f))).copy()
        large = r > 4
        z[large] = 1 + np.log1p((1 - f) * np.expm1(-r[large, None])) / r[large, None]
        kernel = np.broadcast_to(w, z.shape).copy()
        kernel[~large] *= np.exp(r[~large, None] * (f - 1))
        kernels.append(kernel / kernel.sum(axis=1, keepdims=True))
        probes = inputs[:, :-1, None] + np.diff(inputs, axis=1)[:, :, None] * z
        nodes.append(probes.reshape(len(names), -1))
        changes.append((np.diff(obs) - np.expm1(-r) * obs[:-1]) / mass)
        weights.append(mass / np.sqrt(len(dt) * len(rows)))
    levels = np.hstack(means)
    coords = {}
    for k, x in zip(names, np.hstack(nodes), strict=True):
        center, scale = slots[k]["center"], slots[k]["scale"]
        if not np.isfinite([center, scale]).all() or scale <= 0:
            raise ValueError("Invalid coordinate normalization")
        coords[k] = np.tanh((x - center) / scale)
    adjust = np.column_stack([np.ones(levels.shape[1]), levels.T])
    return Evidence.make(
        coords,
        np.concatenate(changes),
        adjust,
        np.concatenate(weights),
        np.vstack(kernels),
    )


def from_box(box: dict) -> Evidence:
    case = box["case"]
    return intervals(case["rows"], case["target"], box["slots"], box["decay"])


@lru_cache(maxsize=32)
def grid(template: str) -> np.ndarray:
    """Use fixed trial directions independent of the proposed outer function."""
    if template not in TEMPLATES:
        raise ValueError("Unknown argument template")
    signed = (*SCALES, *(-s for s in SCALES))
    if template in RATIOS:
        return np.asarray(list(product(signed, SCALES)))
    if template == INTERACTION:
        directions = [
            a for a in product((-1, -0.5, 0.5, 1), repeat=3) if max(map(abs, a)) == 1
        ]
    elif "B" in template:
        directions = [
            (u, v)
            for u, v in product((-1, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1), repeat=2)
            if max(abs(u), abs(v)) == 1
        ]
    else:
        directions = [(-1,), (1,)]
    return np.vstack([s * np.asarray(directions) for s in SCALES])


def _probe_values(shape: formula.Shape, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate each fixed probe on a matrix of input locations."""
    theta = grid(shape.text)
    env = {k: t[:, None] for k, t in zip(shape.parameters, theta.T, strict=True)}
    return shape.tree.read({"X": x, "Y": y, **env})


def _effects(
    node: formula.Node, t: np.ndarray, c: float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a reviewed operation tree, retaining validity separately per row."""
    good = np.ones(t.shape[0], bool)

    def walk(p):
        if p.value is not None:
            return np.float64(p.value)
        if not p.args:
            return {"X": t, "C": np.float64(c)}[p.op]
        value = formula.MATH[p.op](*(walk(child) for child in p.args))
        ok = np.abs(value) <= formula.MAX_VALUE
        good[:] &= np.all(ok, axis=-1) if ok.ndim == 2 else np.all(ok)
        return value

    with np.errstate(all="ignore"):
        return np.broadcast_to(walk(node), t.shape), good


@dataclass(frozen=True)
class Bank:
    """Precompute generic inner arguments once for a chosen input pair."""

    data: Evidence
    pair: tuple[str, str]
    trials: tuple[np.ndarray, ...]

    @classmethod
    def make(cls, data: Evidence, pair: tuple[str, str]) -> Bank:
        if (
            len(set(pair)) != 2
            or len(pair) != 2
            or not set(pair) <= data.coordinates.keys()
        ):
            raise ValueError("Choose two distinct measured coordinates")
        x, y = (data.coordinates[k] for k in pair)
        trials = tuple(_probe_values(formula.compile_form(t), x, y) for t in TEMPLATES)
        return cls(data, pair, trials)

    def rank(self, operation: str) -> dict:
        """Rank templates for one proposed operation before any nonlinear fit."""
        body = operations.normalize(operation)
        shape = formula.compile_form(operations.bind(body, "X"))
        params = bool(shape.parameters)
        ranked = []
        for j, (arg, t) in enumerate(zip(TEMPLATES, self.trials, strict=True)):
            try:
                operations.bind(body, arg)
            except ValueError:
                continue
            best = -1.0
            valid = 0
            count = 0
            for c in C_VALUES if params else (0.0,):
                value, good = _effects(shape.tree, t, c)
                count += len(t)
                if good.any():
                    score = self.data.scores(value[good])
                    valid += int(np.sum(score >= 0))
                    best = max(best, float(np.max(score)))
            ranked.append(
                {
                    "template": arg,
                    "index": j,
                    "score": best if best >= 0 else None,
                    "informative": valid,
                    "probes": count,
                }
            )
        ranked.sort(
            key=lambda v: (
                -round(v["score"] if v["score"] is not None else -1, 12),
                len(grid(v["template"])[0]),
                v["index"],
            )
        )
        return {
            "operation": body,
            "pair": list(self.pair),
            "ranking": ranked,
            "resolved": bool(ranked and ranked[0]["score"] is not None),
        }


def rank_pairs(data: Evidence, operation: str) -> list[dict]:
    """Optional full pair search when the caller has more than two drivers."""
    result = [
        Bank.make(data, pair).rank(operation)
        for pair in combinations(data.coordinates, 2)
    ]
    return sorted(
        result, key=lambda r: -(r["ranking"][0]["score"] if r["resolved"] else -1.0)
    )
