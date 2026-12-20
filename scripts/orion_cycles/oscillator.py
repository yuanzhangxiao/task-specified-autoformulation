"""A signed activation, bounded follower, input store and measured response."""

from __future__ import annotations

import math

import numpy as np

from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh

# Dimensionless coordinates. The lower speed multiplier always exceeds zero.
BOX = {
    "memory_rate": (0.05, 14.0),
    "output_rate": (0.01, 5.0),
    "activation_rate": (0.15, 7.0),
    "follower_rate": (0.15, 8.0),
    "excess_gain": (0.08, 6.0),
    "restoring": (0.08, 6.0),
    "tilt": (-2.5, 2.5),
    "fast_gain": (-7.0, 7.0),
    "tilt_gain": (-7.0, 7.0),
    "input_shape": (0.02, 4.0),
    "activation0": (-1.0, 1.0),
    "follower0": (-1.0, 1.0),
    "bias": (-0.8, 0.8),
    "amplitude": (0.7, 2.5),
    "activation_scale": (0.25, 5.0),
    "threshold_shift": (-3.0, 3.0),
    "memory_read": (-6.0, 6.0),
    "follower_read": (-3.0, 3.0),
    "speed_gain": (-0.5, 1.5),
    "fast_modulation": (-3.0, 3.0),
    "follower_modulation": (-6.0, 6.0),
    "follower_gain": (-6.0, 6.0),
}
NAMES = tuple(BOX)
LOW, HIGH = np.array(list(BOX.values())).T


def loop(m, p, lib=math):
    """Keep the steady-command planar rest point in its repelling range."""
    a, nu, gain, restoring, bias, _, tilt, shape = p[2:10]
    beta = 1 + nu / a + gain
    opponent = beta - 1 + restoring
    center = 0.98 * lib.sqrt(gain / beta) * lib.tanh(bias + tilt * m)
    command = lib.atanh(center) - (1 - restoring) * center
    speed = 1 + p[18] * (shape * m) ** 2
    return beta, opponent, center, command, speed


def field(state, u, p, lib=math, *, cut=False):
    """Use present commands only. The cut removes memory from the loop alone."""
    m, x, v, y = state
    k, decay, a, nu = p[:4]
    f = lib.tanh(p[9] * u) / p[9]
    stored = 0.0 if cut else m
    q = f - stored
    beta, w, _, c, speed = loop(stored, p, lib)
    drive = c + beta * x - w * v + (p[7] + p[19] * stored) * q
    dx = speed * a * (lib.tanh(drive) - x)
    dv = speed * nu * (x - v) + (p[21] + p[20] * stored) * q * (1 - v * v)
    source = p[12] + p[13] * lib.tanh(p[14] * x + p[15] + p[16] * m + p[17] * v)
    return k * (f - m), dx, dv, source - decay * y


def equilibrium(p, u: float) -> dict[str, float]:
    """Constant command. Trace and determinant refer to the internal pair."""
    m = math.tanh(p[9] * u) / p[9]
    beta, _, x, _, speed = loop(m, p)
    y = field((m, x, x, 0), u, p)[3] / p[1]
    trace = speed * p[2] * (p[4] - beta * x * x)
    det = speed**2 * p[2] * p[3] * (p[5] * (1 - x * x) + x * x)
    return {
        k: float(z)
        for k, z in {
            "m": m,
            "x": x,
            "v": x,
            "y": y,
            "speed": speed,
            "trace": trace,
            "determinant": det,
        }.items()
    }


def replay(e: Event, params, factor: int, *, cut=False, states=False) -> np.ndarray:
    """Pure scalar RK4 with a causal fixed number of substeps on each interval."""
    grid, ends = mesh(e, STEP, factor)
    p = list(map(float, params))
    z = (0.0, p[10], p[11], float(e.y[0]))
    out = [z]

    def add(delta, h):
        return tuple(v + h * w for v, w in zip(z, delta, strict=True))

    for i, (h, u, w) in enumerate(grid.tolist()):
        a = field(z, u, p, cut=cut)
        b = field(add(a, h / 2), (u + w) / 2, p, cut=cut)
        c = field(add(b, h / 2), (u + w) / 2, p, cut=cut)
        d = field(add(c, h), w, p, cut=cut)
        z = add(
            tuple(t + 2 * (j + k) + f for t, j, k, f in zip(a, b, c, d, strict=True)),
            h / 6,
        )
        if (
            not all(map(math.isfinite, z))
            or max(abs(z[0] * p[9]), abs(z[1]), abs(z[2])) > 1.00001
        ):
            raise ValueError(
                "Unresolved activation or oscillator left its invariant box"
            )
        if i == ends[len(out) - 1]:
            out.append(z)
    return np.array(out) if states else np.array(out)[:, -1]


def checked(e: Event, p) -> tuple[np.ndarray, float]:
    """Reject unresolved output or hidden histories on the supplied grid."""
    z = replay(e, p, 8, states=True)
    for factor in (4, 16):
        other = replay(e, p, factor, states=True)
        gap = float(np.max(abs(z - other)))
        if gap <= 1.0e-5:
            return z[:, -1], gap
    raise ValueError("No agreement of cycle grids")
