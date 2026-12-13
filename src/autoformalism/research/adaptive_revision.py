"""Refine the RK4 grid between bounded optimization stages of a revised ODE."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from autoformalism.research import revision_qualification as qualification
from autoformalism.research.revision_feasibility import Projected
from autoformalism.research.revision_search import ResponseObjective
from autoformalism.research.trajectory_function_fitting import replay_grid

BOUND_RTOL = 1e-5


def near_bound(rate: float, maximum: float) -> bool:
    """A grid limit is numerical evidence to refine, never a physiological limit."""
    if not (rate > 0 and maximum > 0 and np.isfinite([rate, maximum]).all()):
        raise ValueError("Expected positive finite rates")
    return rate >= (1 - BOUND_RTOL) * maximum


def stage(
    obj: ResponseObjective,
    item: dict,
    previous: dict,
    steps: int,
    limit: int,
    *,
    release: bool,
) -> dict:
    """Preserve the physical parameters while changing the integration resolution."""
    e = obj.engine
    e.set_resolution(steps)
    model = Projected(obj)
    old = previous["bound"]
    expected = model.rate.maximum / (2 if release else steps / 2)
    if (
        steps < 4
        or previous.get("grid", [2, 4])[1] != steps
        or not np.isclose(old, expected, rtol=1e-10, atol=0)
    ):
        raise ValueError("Expected one doubling of a rate-limited stage")
    if not release:
        model.rate = replace(model.rate, maximum=old)
    x = e.vector(previous["parameters"])
    if model.rate.value(x) > old * (1 + 1e-10):
        raise ValueError("Predecessor outside its integration limit")
    # The two arms use identical coordinates. Only the numerical ceiling changes.
    shot = model.solve(x, "ratio", limit)
    check = qualification._arm(obj, item, "protected", [[shot]], None)
    point = shot["parameters"]
    rate = model.rate.value(e.vector(point)) if point is not None else None
    return shot | {
        "grid": list(replay_grid(steps)),
        "bound": model.rate.maximum,
        "rate": rate,
        "at_bound": rate is not None and near_bound(rate, model.rate.maximum),
        "passed": check["passed"],
        "reasons": check["reasons"],
        "attempt": check["attempts"][0],
        "loss": check.get("loss"),
        "nmse": check["metrics"]["nmse"] if check["metrics"] else None,
        "grid_gap": check.get("audit", {}).get("features", {}).get("grid_gap"),
        "readout": model.readout.stats,
        "rollouts_per_call": len(model.records),
    }


def disposition(shot: dict, last: int) -> str:
    """Refine at a binding cap, otherwise distinguish a stop from a failed stage."""
    if not shot["passed"]:
        return "unqualified"
    if not shot["attempt"]["terminal_matches"]:
        return "unsettled"
    if not shot["at_bound"]:
        return "interior"
    return "refine" if shot["grid"][0] < last else "resolution_limit"
