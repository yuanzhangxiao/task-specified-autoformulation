"""Saturate a filtered driver while preserving all initial observations."""

from __future__ import annotations

import math
from dataclasses import replace

import casadi as ca
import numpy as np

from scripts.latent_hybrid import graph
from scripts.shape_screen.flow import Law

from . import dynamics as dyn


class UnsupportedStart(ValueError):
    """The original signal cannot be inverted throughout the required gain box."""


def optimal_time(amplitude: float, tau: float) -> float:
    """Exact time of greatest step separation for matched parameters."""
    if not (0 < amplitude < math.inf and 0 < tau < math.inf):
        raise ValueError("Positive finite amplitude and delay required")
    return tau * math.log1p(1 / math.sqrt(1 + amplitude))


def construct(law: Law, item: dict, events: list, cal: dyn.Scale) -> Law:
    """Compile z-z(0) so gain-dependent z(0) is visible to differentiation.

    Each integration schedule carries its fixed h(0) as a constant
    for recovering z(0). This introduces no measured trajectory or new fit.
    The old state, levels and downstream equations see h = g f(z).
    """
    dyn.verify(law, item, events)
    j = law.levels.index(item["hidden"])
    c = (item["origin"] - cal.center) / cal.amplitude
    mult = item["scale"] / cal.amplitude
    schedules = []
    for row in law.schedules:
        x0 = row.start.copy()
        h0 = c + mult * x0[j]
        if not abs(h0) < math.exp(-dyn.LIMIT):
            raise UnsupportedStart("Readout saturation cannot preserve this start")
        x0[j] = 0
        fixed = np.column_stack([row.signals, np.full(len(row.signals), h0)])
        schedules.append(replace(row, start=x0, signals=fixed))
    n, m, p, k = [law.core.size1_in(i) for i in range(4)]
    x, u, theta, e = [
        ca.SX.sym(s, t) for s, t in zip("xupe", (n, m + 1, p + 2, k), strict=True)
    ]
    gain = ca.exp(theta[-2])
    inv_tau = graph.clock(law, events) * ca.exp(-theta[-1]) / item["time_constant"]
    z = x[j] + u[-1] / (gain - ca.fabs(u[-1]))
    h = gain * z / (1 + ca.fabs(z))
    old = ca.SX(x)
    old[j] = (h - c) / mult
    rates, outputs, levels = law.core(old, u[:m], theta[:p], e)
    driver = (outputs[law.targets.index(item["driver"])] - cal.center) / cal.amplitude
    rates[j] = inv_tau * (driver - z)
    core = ca.Function("saturate_after", [x, u, theta, e], [rates, outputs, levels])
    return replace(
        law,
        core=core,
        point=np.r_[law.point, 0.0, 0.0],
        free=[p, p + 1],
        schedules=schedules,
    )
