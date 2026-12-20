"""One causal input filter and one edited edge in a single response law."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from scripts.orion_cycles import oscillator as base
from scripts.orion_cycles.model import equations as original
from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh

SOURCES = {"store": "m", "intensity": "m^2", "change": "q^2"}
SITES = ("activation", "inhibition", "clock", "production")
EDGES = tuple(f"{src}-{site}" for src, site in product(SOURCES, SITES))
BOX = {**base.BOX, "lag_rate": (0.04, 12.0), "lag_gain": (-8.0, 8.0)}
NAMES = tuple(BOX)
LOW, HIGH = np.array(list(BOX.values())).T


def split(edge: str) -> tuple[str, str]:
    if edge not in EDGES:
        raise ValueError("Unknown memory edge")
    src, site = edge.split("-")
    return src, site


def equations(edge: str) -> dict:
    """Export explicit equations for the selected graph only."""
    src, site = split(edge)
    eq = original()
    eq.update(
        {
            "d": SOURCES[src],
            "dh/ds": "lag_rate*(d-h)",
            "L": "lag_gain*h"
            if src == "change" or site == "clock"
            else "lag_gain*(d-h)",
            "initial": eq["initial"] + ", h=0",
        }
    )
    if site == "activation":
        eq["drive"] += "+L"
    elif site == "inhibition":
        eq["dv/ds"] += "+L*(1-v^2)"
    elif site == "clock":
        eq["speed"] = "(" + eq["speed"] + ")*(1+0.5*tanh(L))"
    else:
        eq["dy/ds"] = eq["dy/ds"].replace("follower_read*v)", "follower_read*v+L)")
    return eq


def field(state, u, p, edge: str, lib=math, *, cut=False):
    """The store drives h. Neither can receive information from the output."""
    src, site = split(edge)
    m, x, v, h, y = state
    q = lib.tanh(p[9] * u) / p[9] - m
    d = m if src == "store" else (m * m if src == "intensity" else q * q)
    addition = p[-1] * (h if src == "change" or site == "clock" else d - h)
    dm = p[0] * q
    production = p[14] * x + p[15] + p[16] * m + p[17] * v
    if cut:
        # Remove all memory entering the loop. Preserve direct input and readout.
        q = lib.tanh(p[9] * u) / p[9]
        m = 0.0
        if site != "production":
            addition = 0.0
    beta, w, _, c, speed = base.loop(m, p, lib)
    drive = c + beta * x - w * v + (p[7] + p[19] * m) * q
    bias = (p[21] + p[20] * m) * q
    if site == "activation":
        drive += addition
    elif site == "inhibition":
        bias += addition
    elif site == "clock":
        speed *= 1 + 0.5 * lib.tanh(addition)
    else:
        production += addition
    return (
        dm,
        speed * p[2] * (lib.tanh(drive) - x),
        speed * p[3] * (x - v) + bias * (1 - v * v),
        p[-2] * (d - h),
        p[12] + p[13] * lib.tanh(production) - p[1] * y,
    )


def replay(e: Event, p, edge: str, factor: int, *, cut=False) -> np.ndarray:
    """Scalar RK4 for certification. Resolve every supplied input corner."""
    grid, last = mesh(e, STEP, factor)
    p = list(map(float, p))
    src, _ = split(edge)
    max_lag = {"store": 1 / p[9], "intensity": 1 / p[9] ** 2, "change": 4 / p[9] ** 2}[
        src
    ]
    z = (0.0, p[10], p[11], 0.0, float(e.y[0]))
    out = [z]

    def add(delta, h):
        return tuple(v + h * w for v, w in zip(z, delta, strict=True))

    for i, (dt, left, right) in enumerate(grid.tolist()):
        mid = (left + right) / 2
        a = field(z, left, p, edge, cut=cut)
        b = field(add(a, dt / 2), mid, p, edge, cut=cut)
        c = field(add(b, dt / 2), mid, p, edge, cut=cut)
        d = field(add(c, dt), right, p, edge, cut=cut)
        z = add(
            tuple(t + 2 * (j + k) + l4 for t, j, k, l4 in zip(a, b, c, d, strict=True)),
            dt / 6,
        )
        if (
            not all(map(math.isfinite, z))
            or max(abs(z[0] * p[9]), abs(z[1]), abs(z[2]), abs(z[3]) / max_lag)
            > 1.00001
            or (src != "store" and z[3] < -1.0e-6)
        ):
            raise ValueError("Unresolved memory trajectory")
        if i == last[len(out) - 1]:
            out.append(z)
    return np.array(out)


def checked(e: Event, p, edge: str):
    """Return the fixed reference grid only with a second grid in agreement."""
    z = replay(e, p, edge, 8)
    for factor in (4, 16):
        gap = float(np.max(abs(z - replay(e, p, edge, factor))))
        if gap <= 1.0e-5:
            return z[:, -1], gap
    raise ValueError("Unresolved state histories")
