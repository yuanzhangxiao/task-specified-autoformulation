"""Fit a closed response from scratch. No coefficients from previous models."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.integrated_forecast import inputs
from scripts.peak_preservation.dominance import Violations
from scripts.shape_response import anchors, criteria

from . import dynamics as dyn


@dataclass
class Matched:
    """Do not let the input represented by the most pairs dominate the objective."""

    rows: list[dict]
    targets: list[str]
    checks: list[dict]
    stimulus: str

    def __post_init__(self):
        ids = {r["trajectory_id"]: i for i, r in enumerate(self.rows)}
        n = len(self.rows[0]["time"])
        self.active = []
        for driver in sorted({q["driver"] for q in self.checks} - {self.stimulus}):
            part = [
                q for q in self.checks if q["driver"] == driver and q["informative"]
            ]
            if not part:
                continue
            for q in part:
                i, j = ids[q["on"]], ids[q["off"]]
                k = self.targets.index(q["target"])
                mag = q["rms"] * np.sqrt(n - q["start"])
                self.active.append((i, j, k, q["start"], 1.0 / (mag * sqrt(len(part)))))

    def block(self, err):
        return (
            np.vstack(
                [
                    (err[i, a:, k] - err[j, a:, k]) * gain
                    for i, j, k, a, gain in self.active
                ]
            )
            if self.active
            else np.zeros((0, err.shape[-1]))
        )


def exact(c, rows):
    return criteria.stage(
        rows, [r["targets"] for r in rows], c["scales"], c["driver"], c["domains"]
    )


def signals(c, rows):
    """Use public inputs and starts for simulation; freeze targets separately."""
    obs = [r["targets"] for r in rows]
    return [inputs(r) for r in rows], obs, exact(c, rows)["changes"]


def initial(candidate, g):
    rates = candidate["source"]
    link = candidate["links"][str(g["interact"])]["params"]
    p = [*rates[:4], *link]
    if g.get("intermediate") and g["slow"] > 1:
        p.append(0.2)
    if g.get("speed"):
        p.append(0.0)
    if g.get("adapt"):
        p.extend([0.0, 0.3])
    p.extend(rates[4:])
    p.extend(0.0 for port in g["ports"] for _ in port)
    return np.clip(np.asarray(p), *np.array([z[1:] for z in dyn.names(g)]).T)


class Objective:
    def __init__(self, c, rows, g, data):
        designs, obs, checks = data
        self.g = g
        self.y = np.stack([[r[k] for k in g["targets"]] for r in obs]).transpose(
            0, 2, 1
        )
        self.scale = np.array(g["units"])
        self.start = np.asarray(g["center"])
        self.budget = sqrt(self.y[:, 1:].size)
        self.slope = 0.5 / np.maximum(
            1 / (self.y.shape[1] - 1),
            np.sqrt(np.mean(np.diff(self.y / self.scale, axis=1) ** 2, axis=(0, 1))),
        )
        self.indices = [
            i for i, r in enumerate(rows) if r["trajectory_id"] in c["driver"]["events"]
        ]
        a = SimpleNamespace(
            names=g["targets"], t=rows[0]["time"], std=abs(self.scale), d=c["driver"]
        )
        self.anchor = anchors.Anchors(a, [rows[i] for i in self.indices], [0, 1])
        self.pairs = Matched(rows, g["targets"], checks, c["driver"]["driver"])
        self.cones = Violations(rows, g["targets"], checks)
        self.step = dyn.Solver(g, designs, tangent=True)
        self.previous = {}

    def blocks(self, p):
        if self.previous and np.array_equal(p, self.previous["p"]):
            return self.previous["blocks"]
        result = np.zeros((*self.y.shape, len(p) + 1))
        result[:, 0, :, 0] = self.y[:, 0]
        increment = np.stack(self.step(p)) * self.scale[:, None]
        increment[..., 0] += self.start
        result[:, 1:] = increment
        cone = self.cones.block(result)
        result[..., 0] -= self.y
        pair = self.pairs.block(result)
        residual = result / self.scale[:, None]
        fit = residual[:, 1:].reshape(-1, len(p) + 1)
        slope = (np.diff(residual, axis=1) * self.slope[:, None]).reshape(
            -1, len(p) + 1
        )
        points = self.anchor.block(residual[self.indices, 1:])
        parts = (fit, slope, points, pair, cone)
        self.previous = {"p": p.copy(), "blocks": parts}
        return parts


def optimize(obj, start, *, budget=60, pair=0.5, turns=0.5, cone=0.0):
    """Ladder of objectives. Every simulation already uses the whole event."""
    bounds = dyn.names(obj.g)
    x = np.array(start, float)
    if x.size != len(bounds):
        raise ValueError("Different starting parameters")
    faults = 0

    def evaluate(p):
        nonlocal faults
        try:
            terms = obj.blocks(p)
        except ArithmeticError:
            faults += 1
            if not obj.previous:
                raise
            n = sum(len(block) for block in obj.previous["blocks"])
            return np.full((n, len(p) + 1), 1.0e20)
        if any(not np.isfinite(value).all() for value in terms):
            raise ArithmeticError("Divergent derivative")
        return np.vstack(
            [
                r * w
                for r, w in zip(
                    terms,
                    (1.0, 1.0, turns, pair * obj.budget, cone * obj.budget),
                    strict=True,
                )
            ]
        )

    sol = least_squares(
        lambda p: evaluate(p)[:, 0],
        x,
        jac=lambda p: evaluate(p)[:, 1:],
        bounds=np.array([m[1:] for m in bounds]).T,
        x_scale="jac",
        max_nfev=budget,
        ftol=1.0e-8,
        xtol=1.0e-8,
    )
    return {
        "graph": obj.g,
        "coefficients": {k: float(v) for (k, *_), v in zip(bounds, sol.x, strict=True)},
        "converged": bool(sol.success),
        "objective": float(sol.cost),
        "calls": int(sol.nfev),
        "faults": faults,
        "pair_weight": pair,
        "anchor_weight": turns,
        "cone_weight": cone,
    }


def quality(c, rows, model, data):
    curves = dyn.simulate(model, data[0], factor=4)
    stage = criteria.stage(rows, curves, c["scales"], c["driver"], c["domains"])
    metrics = criteria.report(stage)
    second = [
        v
        for v in stage["changes"]
        if v["driver"] != c["driver"]["driver"] and v["informative"]
    ]
    return metrics | {
        "secondary": [
            {
                k: q[k]
                for k in (
                    "driver",
                    "target",
                    "peak_time",
                    "observed",
                    "predicted",
                    "resolved",
                    "relative_rmse",
                )
            }
            for q in second
        ]
    }
