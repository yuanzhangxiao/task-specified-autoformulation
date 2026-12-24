"""Check when a supplied internal coordinate is exactly a filtered target."""

from __future__ import annotations

import casadi as ca
import numpy as np

from scripts.coupled_revision import numeric, system

from . import graph


def _constant(x):
    return float(x) if x.is_constant() else np.nan


def transfer(law, events, driver: str, hidden: str, target: str) -> dict | None:
    """Return a scalar filter only when its input and decay slopes are constant.

    In integration units the internal coordinate obeys m' = a x - b m + c.
    Thus z = (b m - c) / a has the driver's units and (1/b) z' = x - z.
    A nonconstant receiver slope has no single gain and is left unreported.
    """
    if driver not in law.targets or target not in law.targets:
        return None
    x, u = system.args(law.core)
    d, h, j = map(law.levels.index, (driver, hidden, target))
    if max(d, h) >= x.numel() or d == h:
        return None
    f, y, _ = law.core(x, u, ca.SX(law.point), ca.SX.zeros(len(law.ports)))
    q = ca.vertcat(x, u)
    source = y[law.targets.index(driver)]
    dx = ca.jacobian(source, q)
    dm = ca.jacobian(f[h], q)
    if not dx.is_constant() or not dm.is_constant():
        return None
    src = np.asarray(ca.DM(dx)).ravel()
    row = np.asarray(ca.DM(dm)).ravel()
    if (
        np.count_nonzero(src) != 1
        or src[d] == 0
        or np.count_nonzero(row) != 2
        or row[d] == 0
        or row[h] >= 0
    ):
        return None
    a, b = row[d] / src[d], -row[h]
    value = ca.Function("origins", [x, u], [f[h], source])
    c, y0 = value(0, 0)
    c = float(c) - a * float(y0)
    factor = graph.clock(law, events)
    errors = []
    for event, s in zip(events, law.schedules, strict=True):
        z = (b * s.start[h] - c) / a
        errors.append(abs(z - event["initial"][driver]))
    if j >= x.numel():
        slope = _constant(ca.jacobian(y[law.targets.index(target)], x)[h])
        kind = "level"
    else:
        output = _constant(ca.jacobian(y[law.targets.index(target)], x)[j])
        slope = _constant(ca.jacobian(f[j], x)[h]) * output / factor
        kind = "rate"
    gain = slope * a / b
    return {
        "driver": driver,
        "target": target,
        "hidden": hidden,
        "receiver": kind,
        "time_constant": float(factor / b),
        "scale": float(b / a),
        "origin": float(-c / a),
        "start_discrepancy": float(max(errors)),
        "direct_slope": float(gain) if np.isfinite(gain) else None,
    }


def memories(team, model, events, existing):
    law = numeric.bundle(team, model)
    result = []
    for route in existing:
        if not {route["driver"], route["state"], route["target"]} <= set(law.levels):
            continue
        item = transfer(law, events, route["driver"], route["state"], route["target"])
        if item:
            result.append(item)
    return result
