"""Use measured training paths to initialize, never to forecast.

Fix the shape of the production law and the memory rates. Conditional on
an output trace, each unobserved port is a linear nonautonomous ODE. Its
initial value and drive coefficients enter the output balance linearly.
This projection ranks placements cheaply. Interval error cannot certify
that an equation is impossible or replace free simulation.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares

from autoformalism.research.integrated_forecast import inputs

from . import ports

RATES = (3.0, 16.0, 64.0)
SLOPES = (-1.0, -0.35, 0.35, 1.0)
MIN_RATE, MAX_RATE = 0.05, 240.0


def data(d: dict, rows: list[dict]) -> dict[str, np.ndarray]:
    """Stack intervals, explicitly delimiting each trajectory."""
    parts = []
    for row in rows:
        h, signals, _ = ports.arrays(d, inputs(row))
        y = ports.series(d, d["target"], row["targets"][d["target"]])
        if y.shape != (len(h) + 1,):
            raise ValueError("Time and target dimensions differ")
        parts.append(
            {
                "h": h,
                "start": np.arange(h.size) == 0,
                "left": y[:-1],
                "right": y[1:],
                "u0": signals[:-1],
                "u1": signals[1:],
                "weight": np.full(len(h), 1.0 / np.sqrt(len(h) * len(rows))),
            }
        )
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def transitions(h: np.ndarray, start: np.ndarray, rate, a, b):
    """All unit responses for z'=u-rate*z, including a shared initial value.

    A lower bidiagonal system gives every right endpoint. At a new event
    the entry linking it to the previous trajectory is identically zero.
    Input interpolation is linear and the rate is frozen per interval.
    """
    x = h * rate
    decay = np.exp(-x)
    p = -np.expm1(-x) / x
    q = np.where(x < 1.0e-5, 0.5 - x / 6 + x * x / 24, (1 - p) / x)
    rhs = np.column_stack(
        [start * decay, h[:, None] * ((p - q)[:, None] * a + q[:, None] * b)]
    )
    band = np.array([np.ones_like(decay), np.r_[-decay[1:] * (~start[1:]), 0.0]])
    right = solve_banded((1, 0), band, rhs, check_finite=False)
    left = np.roll(right, 1, axis=0)
    left[start] = 0.0
    left[start, 0] = 1.0
    return left, right


def basis(record: dict, p: dict) -> dict:
    """Conditional responses for the full set of ports, before subsetting."""
    h, start = record["h"], record["start"]
    a, b, y0, y1 = (record[k] for k in ("u0", "u1", "left", "right"))
    u = 0.5 * (a + b)
    y = 0.5 * (y0 + y1)
    columns = {"bias": np.ones_like(y), "outflow": -y}
    for i in range(a.shape[1]):
        columns[f"drive{i}"] = u[:, i]
    if "exchange_rate" in p:
        r = p["exchange_rate"]
        z0, z1 = transitions(
            h, start, r, np.column_stack([y0, a]), np.column_stack([y1, b])
        )
        # Averaging the ODE gives the exact interval mean of each response.
        columns["exchange_start"] = (z0[:, 0] - z1[:, 0]) / (h * r)
        columns["coupling"] = (z0[:, 1] - z1[:, 1]) / h
        for i in range(a.shape[1]):
            columns[f"exchange{i}"] = u[:, i] + (z0[:, 2 + i] - z1[:, 2 + i]) / h
    f0 = ports.gain(y0, p.get("slope", 0.0))
    f1 = ports.gain(y1, p.get("slope", 0.0))
    if "source_rate" in p:
        r = p["source_rate"] + p.get("feedback_rate", 0.0) * ports.gain(
            y, p.get("slope", 0.0)
        )
        one = np.ones_like(h)
        w0, w1 = transitions(
            h, start, r, np.column_stack([one, a]), np.column_stack([one, b])
        )
        v = 0.5 * (f0[:, None] * w0 + f1[:, None] * w1)
        columns["source_start"] = v[:, 0]
        columns["renewal"] = v[:, 1]
        for i in range(a.shape[1]):
            columns[f"source{i}"] = v[:, 2 + i]
    return {
        "terms": columns,
        "a": a,
        "b": b,
        "f0": f0,
        "f1": f1,
        "weight": h * record["weight"],
        "delta": (y1 - y0) * record["weight"],
    }


def _matrix(g: ports.Graph, cache: dict):
    terms = cache["terms"].copy()
    a, b = cache["a"], cache["b"]
    f0, f1 = cache["f0"], cache["f1"]
    if g.x is not None:
        terms["source_scale"] = 0.5 * (f0 * a[:, g.x] + f1 * b[:, g.x])
        terms["source_offset"] = 0.5 * (f0 + f1)
    if g.q is not None:
        terms["exchange_scale"] = 0.5 * (a[:, g.q] + b[:, g.q])
    return np.column_stack([terms[k] for k in g.weights()]) * cache["weight"][:, None]


def linear(g: ports.Graph, cache: dict):
    """Two sign constraints. Check the faces if the interior is infeasible."""
    a, b = _matrix(g, cache), cache["delta"]
    scale = np.maximum(np.linalg.norm(a, axis=0), 1e-12)
    v = a / scale
    gram = v.T @ v + 1e-12 * np.eye(v.shape[1])
    xy = v.T @ b
    keys = g.weights()
    constrained = [
        keys.index("outflow"),
        keys.index("coupling" if g.q is None else "exchange_scale"),
    ]
    estimates = []
    for face in ([], constrained[:1], constrained[1:], constrained):
        x = np.zeros(len(keys))
        free = np.ones(len(keys), bool)
        free[face] = False
        x[free] = np.linalg.solve(gram[np.ix_(free, free)], xy[free])
        if np.any(x[constrained] < 0):
            continue
        residual = v @ x - b
        estimates.append((residual @ residual, residual, x / scale))
        if not face:
            break
    loss, residual, x = min(estimates, key=lambda q: q[0])
    return float(loss), residual, dict(zip(keys, map(float, x), strict=True))


def grid(g: ports.Graph):
    choices = [SLOPES if k == "slope" else RATES for k in g.nonlinear()]
    for rates in itertools.product(*choices):
        yield dict(zip(g.nonlinear(), rates, strict=True))


def screen(d: dict, rec: dict) -> list[dict]:
    """Keep all graph identities. Only the best grid seed per graph is needed."""
    candidates = sorted(ports.graphs(d), key=lambda g: tuple(g.nonlinear()))
    result = []
    for _, family in itertools.groupby(candidates, lambda g: tuple(g.nonlinear())):
        group = list(family)
        best = {}
        for params in grid(group[0]):
            cache = basis(rec, params)
            for g in group:
                loss, _, coeff = linear(g, cache)
                if g not in best or loss < best[g]["projected"]:
                    best[g] = {
                        "graph": g.record(),
                        "projected": loss,
                        "p": params | coeff,
                    }
        result.extend(best.values())
    return sorted(result, key=lambda r: r["projected"])


def representatives(records: list[dict], per_class: int = 2) -> list[dict]:
    """Stratify the finite budget by operation and measured/hidden roles."""
    keep = []
    seen = {}
    for item in sorted(records, key=lambda r: r["projected"]):
        g = ports.Graph.restore(item["graph"])
        key = (g.law, g.x is None, g.q is None)
        if seen.get(key, 0) < per_class:
            keep.append(item)
            seen[key] = seen.get(key, 0) + 1
    return keep


def refine(rec: dict, seed: dict, calls: int = 45) -> dict:
    """Continuous variable projection before freeing the trajectories."""
    g = ports.Graph.restore(seed["graph"])
    keys = g.nonlinear()
    if not keys:
        return seed | {"evaluations": 0}

    def coefficients(x):
        return {
            n: float(v if n == "slope" else np.exp(v))
            for n, v in zip(keys, x, strict=True)
        }

    start = [seed["p"][n] if n == "slope" else np.log(seed["p"][n]) for n in keys]
    bounds = [
        (-4.0, 4.0) if n == "slope" else (np.log(MIN_RATE), np.log(MAX_RATE))
        for n in keys
    ]

    def residual(x):
        return linear(g, basis(rec, coefficients(x)))[1] * 1e4

    result = least_squares(residual, start, bounds=np.array(bounds).T, max_nfev=calls)
    p = coefficients(result.x)
    loss, _, coeff = linear(g, basis(rec, p))
    return {
        "graph": seed["graph"],
        "projected": loss,
        "p": p | coeff,
        "evaluations": result.nfev,
    }
