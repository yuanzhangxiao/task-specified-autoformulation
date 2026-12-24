"""Conditional step response for affine immediate and filtered effects."""

from __future__ import annotations

import math

import casadi as ca
import numpy as np

from scripts.coupled_revision import system


def coefficients(law, info: dict) -> dict | None:
    """Hold all other coordinates fixed and check the slopes of the compiled readout.

    The call site already verified the exact scalar filter in driver units.
    A nonlinear readout or a dynamic recipient has no such local level formula.
    """
    if info["receiver"] != "level" or info["direct_slope"] is None:
        return None
    driver, target = info["driver"], info["target"]
    x, u = system.args(law.core)
    d, h = law.levels.index(driver), law.levels.index(info["hidden"])
    if max(h, d) >= x.numel() or h == d:
        raise ValueError("Invalid coordinates for a filter")
    _, y, _ = law.core(x, u, ca.SX(law.point), ca.SX.zeros(len(law.ports)))
    src = y[law.targets.index(driver)]
    output = y[law.targets.index(target)]
    row = ca.jacobian(src, ca.vertcat(x, u))
    if (
        not row.is_constant()
        or np.count_nonzero(ca.DM(row).full()) != 1
        or float(row[d]) == 0
    ):
        return None
    slopes = ca.jacobian(output, x)
    if not slopes[d].is_constant() or not slopes[h].is_constant():
        return None
    now = float(slopes[d]) / float(row[d])
    delayed = float(slopes[h]) / info["scale"]
    if not math.isclose(delayed, info["direct_slope"], rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Filter gain does not replay")
    # Recover the coefficients a second way. Unit changes in physical
    # coordinates must give the same answer in the compiled equation.
    code = ca.Function("conditional", [x, u], [output])
    for start in law.schedules:
        coords = np.asarray(start.start, float).copy()
        signals = start.signals[0]
        f0 = float(code(coords, signals))
        for i, scale, slope in ((d, float(row[d]), now), (h, info["scale"], delayed)):
            after = coords.copy()
            after[i] += 1.0 / scale
            diff = float(code(after, signals)) - f0
            if not math.isclose(diff, slope, rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError("Failed direct test on a fitted equation")
    plateau = now + delayed
    change = None
    if now * plateau < 0.0:
        change = -info["time_constant"] * math.log(plateau / delayed)
    return {"immediate": now, "delayed": delayed, "limit": plateau, "reversal": change}
