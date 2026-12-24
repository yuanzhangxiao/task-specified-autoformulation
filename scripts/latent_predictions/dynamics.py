"""Swap one verified affine response inside a coupled model. No LLM expression input."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import casadi as ca
import numpy as np

from scripts.latent_hybrid import explain, graph
from scripts.shape_screen import flow

from . import questions

FAMILIES = ("single", *questions.RIVALS)
LIMIT = math.log(4.0)


@dataclass(frozen=True)
class Scale:
    """An affine change to a common dimensionless coordinate, learned on training."""

    center: float
    amplitude: float

    def __post_init__(self):
        if not math.isfinite(self.center) or not 0 < self.amplitude < math.inf:
            raise ValueError("Invalid calibration")


def scale(law: flow.Law, item: dict, rows: list[dict]) -> Scale:
    """Allow any units and signs. A never-excited memory is uninformative."""
    if len(rows) != len(law.schedules) or any(
        row.get("split", "train") != "train"
        or row["trajectory_id"].startswith(("val_", "validation_", "test_"))
        for row in rows
    ):
        raise ValueError("Use training only")
    idx = law.levels.index(item["hidden"])
    starts = [item["origin"] + item["scale"] * v.start[idx] for v in law.schedules]
    center = float(np.median(starts))
    d = np.concatenate([r["targets"][item["driver"]] for r in rows])
    magnitudes = abs(d - center)
    if d.ndim != 1 or not np.isfinite(d).all() or np.ptp(d) == 0:
        raise ValueError("No training variation")
    s = float(np.quantile(magnitudes, 0.95))
    return Scale(center, s or float(magnitudes.max()))


def verify(law: flow.Law, item: dict, events: list[dict]) -> None:
    """Check the driver, receiving equation, projection and time units anew."""
    if any("targets" in r for r in events):
        raise ValueError("Pass public schedules without target histories")
    actual = explain.transfer(
        law, events, item["driver"], item["hidden"], item["target"]
    )
    if (
        not actual
        or not actual["direct_slope"]
        or actual["receiver"] != item["receiver"]
        or not np.allclose(
            [actual[k] for k in FIELDS], [item[k] for k in FIELDS], atol=0.0, rtol=1e-10
        )
    ):
        raise ValueError("Unsupported or altered response")
    if law.levels.index(item["hidden"]) >= law.core.size1_in(0):
        raise ValueError("Only hidden differential responses are supported")


FIELDS = ("scale", "origin", "time_constant", "direct_slope")


def compile_law(
    law: flow.Law, item: dict, events: list[dict], cal: Scale, kind: str
) -> flow.Law:
    """Replace one rate, preserving the measured readouts, resets and all feedback.

    Internal m is in the original solver units, z = origin + scale*m has
    the units of the physical driver, h = (z-center)/amplitude. The extra
    serial state w starts at h(0). In the alias control the solver stores
    r=2h instead of m and restores m before every downstream calculation.
    """
    if kind not in FAMILIES:
        raise ValueError("Unregistered alternative")
    verify(law, item, events)
    n, m, p, k = (law.core.size1_in(i) for i in range(4))
    j = law.levels.index(item["hidden"])
    serial = kind == "serial"
    alias = kind == "rescaled"
    state, u, theta, ports = [
        ca.SX.sym(key, size)
        for key, size in zip("xupe", (n + serial, m, p + 2, k), strict=True)
    ]
    c = (item["origin"] - cal.center) / cal.amplitude
    mult = item["scale"] / cal.amplitude
    old = ca.SX(state[:n])
    if alias:
        old[j] = (state[j] / 2 - c) / mult
    rates, y, levels = law.core(old, u, theta[:p], ports)
    d = y[law.targets.index(item["driver"])]
    driver = (d - cal.center) / cal.amplitude
    h = c + mult * old[j]
    gain = ca.exp(theta[-2])
    inv_tau = graph.clock(law, events) * ca.exp(-theta[-1]) / item["time_constant"]
    phi = driver / (1 + ca.fabs(driver)) if kind == "saturating" else driver
    rhs = gain * phi
    labels = list(law.levels)
    if serial:
        aux = "@latent_transit"
        while aux in labels:
            aux += "_"
        labels.insert(n, aux)
        w = state[n]
        rates[j] = 2 * inv_tau * (w - h) / mult
        rates = ca.vertcat(rates, 2 * inv_tau * (rhs - w))
        levels = ca.vertcat(levels[:n], w, levels[n:])
    elif alias:
        rates[j] = inv_tau * (2 * rhs - state[j])
    else:
        rates[j] = inv_tau * (rhs - h) / mult
    core = ca.Function("response_" + kind, [state, u, theta, ports], [rates, y, levels])
    schedules = []
    for schedule in law.schedules:
        start = schedule.start.copy()
        init = c + mult * start[j]
        if serial:
            start = np.r_[start, init]
        if alias:
            start[j] = 2 * init
        schedules.append(replace(schedule, start=start))
    return replace(
        law,
        core=core,
        levels=labels,
        schedules=schedules,
        point=np.r_[law.point, 0.0, 0.0],
        free=[p, p + 1],
    )


def point(law: flow.Law, params: list[float]) -> flow.Law:
    """Restore the fitted log gain and log mean-time multiplier."""
    q = np.array(params, dtype=float)
    if q.shape != (2,) or not np.isfinite(q).all() or max(abs(q)) > LIMIT + 1e-12:
        raise ValueError("Invalid response parameters")
    return replace(law, point=np.r_[law.point[:-2], q])


def isolated(kind: str, wave: str, amplitude: float, at: float, sign: int) -> float:
    """Signed receptor contribution, divided by its absolute unit coefficient."""
    if (
        kind not in FAMILIES
        or wave not in ("step", "pulse")
        or sign not in (-1, 1)
        or not 0 < amplitude < math.inf
        or not 0 <= at < math.inf
    ):
        raise ValueError("Unknown isolated test")

    def response(t):
        if t <= 0:
            return 0.0
        if kind == "serial":
            return -math.expm1(-2 * t) - 2 * t * math.exp(-2 * t)
        return -math.expm1(-t)

    size = amplitude / (1 + amplitude) if kind == "saturating" else amplitude
    return (
        sign * size * (response(at) - (response(at - 1.0) if wave == "pulse" else 0.0))
    )
