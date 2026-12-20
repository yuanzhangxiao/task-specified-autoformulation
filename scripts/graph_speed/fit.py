"""Screen one new response rate, then refit each arm from the same parent."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.integrated_forecast import inputs

from . import sites
from .solver import Solver

# Number of function evaluations, with analytic derivatives on every call.
BUDGET = ((1, 32), (2, 12))


class Residual:
    """Equal events and equal targets. Never include the observed start in loss."""

    def __init__(self, g, rows, scales, changes, factor=1):
        if not rows or set(scales) != set(g.labels):
            raise ValueError("Expected fitting events and one scale per target")
        sd = np.asarray([scales[k] for k in g.labels])
        if not np.all(np.isfinite(sd) & (sd > 0)):
            raise ValueError("Undefined scales")
        self.solver = Solver(g, [inputs(r) for r in rows], changes, factor=factor)
        self.data = []
        for r in rows:
            targets = np.asarray([r["targets"][k] for k in g.labels]).T
            y = (targets[1:] - g.center) / g.scale
            if not np.isfinite(y).all() or y.shape != (
                len(r["time"]) - 1,
                len(g.labels),
            ):
                raise ValueError("Invalid target")
            multiplier = g.scale / (sd * np.sqrt(len(rows) * y.size))
            self.data.append((y, multiplier))
        self.point = None
        self.calls = 0

    def compute(self, point):
        if self.point is None or not np.array_equal(point, self.point):
            self.calls += 1
            blocks = []
            for flow, (y, multiplier) in zip(
                self.solver(point), self.data, strict=True
            ):
                flow[..., 0] -= y
                flow *= multiplier[None, :, None]
                blocks.append(flow.reshape(-1, flow.shape[-1]))
            value = np.vstack(blocks)
            if not np.isfinite(value).all():
                raise ArithmeticError("Nonfinite score")
            self.value = value
            self.point = np.array(point, copy=True)
        return self.value

    def residual(self, point):
        return self.compute(point)[:, 0]

    def jac(self, point):
        return self.compute(point)[:, 1:]


def screen(g, rows, scales):
    """A single derivative pass for every eligible rule, evaluated at zero."""
    changes = g.candidates()
    if not changes:
        raise ValueError("No existing response rate to revise")
    problem = Residual(g, rows, scales, changes)
    results = problem.compute(g.init(len(changes)))
    pivot = 1 + len(g.free)
    return {
        "sites": [s.json() for s in changes],
        **sites.screen(results[:, 0], results[:, 1:pivot], results[:, pivot:]),
    }


def optimize(g, rows, scales, edits, budget=BUDGET):
    """Fit the old graph alone or with one edit. Start with the edit off."""
    a = g.init(len(edits))
    g.validate(a, edits)
    log = []
    for factor, cap in budget:
        obj = Residual(g, rows, scales, edits, factor=factor)
        try:
            fit = least_squares(
                obj.residual,
                a,
                jac=obj.jac,
                bounds=g.limits(len(edits)),
                x_scale="jac",
                ftol=1e-10,
                gtol=1e-10,
                xtol=1e-10,
                max_nfev=cap,
            )
        except ArithmeticError as error:
            log.append({"mesh": factor, "calls": obj.calls, "reason": str(error)})
            return {"iterations": log, "failed": True}
        if obj.calls > cap:
            raise RuntimeError("Exceeded fitting budget")
        g.validate(fit.x, edits)
        log.append(
            {
                "mesh": factor,
                "calls": obj.calls,
                "cap": cap,
                "status": int(fit.status),
                "nmse": float(2 * fit.cost),
                "optimality": float(fit.optimality),
            }
        )
        a = fit.x
    return {"point": a.tolist(), "iterations": log, "failed": False}
