"""Bind a verified rational response in a coupled graph in its original units."""

from __future__ import annotations

import math
from dataclasses import replace

import casadi as ca
import numpy as np
from scipy.optimize import brentq

from scripts.latent_hybrid import graph
from scripts.latent_predictions import dynamics as dyn
from scripts.shape_screen.flow import Law

from . import certificate as cert
from . import rational as ar


class UnsupportedStart(ValueError):
    """The new response cannot reproduce the previous effective initial state."""


def _poly(coeffs: ar.Poly, value):
    acc = 0.0
    for coef in reversed(coeffs):
        acc = acc * value + float(coef)
    return acc


def _signed(f: ar.Map, value):
    """Odd extension v*P(|v|)/Q(|v|), retaining the correct tangent at zero."""
    if f.num[0]:
        raise ValueError("Map has a nonzero intercept")
    size = abs(value) if isinstance(value, float) else ca.fabs(value)
    return value * _poly(f.num[1:], size) / _poly(f.den, size)


def inverse(f: ar.Map, target: float) -> float:
    """Use a monotone inverse. Saturation can make an initial response impossible."""
    if not math.isfinite(target):
        raise UnsupportedStart("Nonfinite initial response")
    if target == 0.0:
        return 0.0
    y = abs(target)
    if len(f.num) == len(f.den) and y >= float(f.num[-1] / f.den[-1]):
        raise UnsupportedStart("Start outside readout range")
    hi = max(1.0, y)
    try:
        for _ in range(64):
            if _signed(f, hi) >= y:
                root = brentq(lambda v: _signed(f, v) - y, 0.0, hi, xtol=1e-15)
                if not math.isclose(_signed(f, root), y, rel_tol=1e-11, abs_tol=1e-13):
                    break
                return math.copysign(root, target)
            hi *= 2.0
    except (ArithmeticError, ValueError, RuntimeError) as exc:
        raise UnsupportedStart("Numerical inverse failed") from exc
    raise UnsupportedStart("Unresolved initial inverse")


def construct(
    law: Law, item: dict, events: list, cal: dyn.Scale, family: cert.Family
) -> Law:
    """Preserve the old effective coordinate in *every* feedback path.

    The driver is an affine differential coordinate verified by dyn.verify.
    It cannot depend algebraically on the replaced memory. Adding a static
    component to this link therefore does not introduce an algebraic loop.
    """
    dyn.verify(law, item, events)
    i = law.targets.index(item["driver"])
    j = law.levels.index(item["hidden"])
    n, m, p, k = (law.core.size1_in(a) for a in range(4))
    extra = family.stages - 1
    state, u, theta, ports = [
        ca.SX.sym(s, dim)
        for s, dim in zip("xupe", (n + extra, m, p + 2, k), strict=True)
    ]
    c = (item["origin"] - cal.center) / cal.amplitude
    scale = item["scale"] / cal.amplitude
    old = ca.SX(state[:n])
    d0 = law.core(old, u, theta[:p], ports)[1][i]
    if ca.depends_on(d0, state[j]):
        raise ValueError("Circular direct response")
    x = (d0 - cal.center) / cal.amplitude
    z = state[j]
    h = _signed(family.readout, z) + _signed(family.direct, x)
    old[j] = (h - c) / scale
    rates, out, levels = law.core(old, u, theta[:p], ports)
    magnitude = ca.fabs(x)
    a = _poly(family.speed.num, magnitude) / _poly(family.speed.den, magnitude)
    inv_time = graph.clock(law, events) * ca.exp(-theta[-1]) / item["time_constant"]
    speed = family.stages * a * inv_time
    goal = ca.exp(theta[-2]) * _signed(family.drive, x)
    labels = list(law.levels)
    if extra:
        label = "@transit"
        while label in labels:
            label += "_"
        labels.insert(n, label)
        w = state[n]
        rates[j] = speed * (w - z)
        rates = ca.vertcat(rates, speed * (goal - w))
        levels = ca.vertcat(levels[:n], w, levels[n:])
    else:
        rates[j] = speed * (goal - z)
    core = ca.Function(
        "response_family", [state, u, theta, ports], [rates, out, levels]
    )
    schedules = []
    params = np.r_[law.point, 0.0, 0.0]
    for row in law.schedules:
        prev = law.core(row.start, row.signals[0], law.point, np.zeros(k))
        x0 = (float(prev[1][i]) - cal.center) / cal.amplitude
        z0 = inverse(
            family.readout, float(c + scale * row.start[j] - _signed(family.direct, x0))
        )
        initial = row.start.copy()
        initial[j] = z0
        if extra:
            initial = np.r_[initial, z0]
        current = core(initial, row.signals[0], params, np.zeros(k))
        actual = np.asarray(current[2]).ravel()
        if extra:
            actual = np.delete(actual, n)
        if not (
            np.allclose(actual, np.asarray(prev[2]).ravel(), rtol=1e-10, atol=1e-10)
            and np.allclose(current[1], prev[1], rtol=1e-10, atol=1e-10)
        ):
            raise UnsupportedStart("Effective start changed")
        schedules.append(replace(row, start=initial))
    return replace(
        law,
        core=core,
        levels=labels,
        point=params,
        free=[p, p + 1],
        schedules=schedules,
    )
