"""Forced activator and recovery with no attracting equilibrium at constant input."""

from __future__ import annotations

import math

import numpy as np

from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh

# Names, bounds in shared normalized units. Positive k, decay, d, w, p, g, A and alpha.
BOX = {
    "memory_rate": (0.05, 12.0),
    "output_rate": (0.01, 5.0),
    "self_gain": (0.05, 5.0),
    "frequency": (0.15, 3.0),
    "recovery_rate": (0.05, 3.5),
    "tilt": (-3.0, 3.0),
    "tilt_gain": (-6.0, 6.0),
    "fast_gain": (-8.0, 8.0),
    "opponent_gain": (-15.0, 15.0),
    "input_shape": (0.02, 4.0),
    "activation0": (-3.0, 3.0),
    "recovery0": (-6.0, 6.0),
    "bias": (-0.8, 0.8),
    "amplitude": (0.7, 2.5),
    "activation_scale": (0.25, 5.0),
    "threshold_shift": (-3.0, 3.0),
    "memory_read": (-5.0, 5.0),
    "frequency_gain": (-3.0, 3.0),
    "self_modulation": (-3.0, 3.0),
    "recovery_read": (-2.0, 2.0),
    "memory_innovation": (-3.0, 3.0),
    "activation_innovation": (-3.0, 3.0),
}
NAMES = tuple(BOX)
LOW, HIGH = np.array(list(BOX.values())).T


def field(z, u, params, lib=math, *, cut=False):
    """Causal forecast dynamics. 'cut' is a diagnostic net path deletion."""
    m, x, v, y = z
    (
        k,
        decay,
        d,
        w,
        p,
        b,
        c,
        h,
        j,
        g,
        _,
        _,
        B,
        A,
        alpha,
        shift,
        out,
        s,
        t,
        r,
        em,
        ex,
    ) = params
    f = lib.tanh(g * u) / g
    stored = 0.0 if cut else m
    q = f - stored
    w2 = w * w * lib.exp(1.6 * lib.tanh(s * stored))
    gain = d * lib.exp(1.2 * lib.tanh(t * stored))
    drive = (w2 + p * gain / 3) * 0.995 * lib.tanh(b + c * stored)
    a = gain * x * (1 - x * x / 3) + p * x + v + h * q
    opponent = (
        -(w2 + p * (p + gain)) * x - p * v + drive + (j + em * stored + ex * x) * q
    )
    readout = B + A * lib.tanh(alpha * x + shift + out * m + r * v) - decay * y
    return k * (f - m), a, opponent, readout


def equilibrium(params, u: float) -> dict[str, float]:
    """Evaluate the unique constant-command equilibrium and loop linearization."""
    p = dict(zip(NAMES, params, strict=True))
    g = p["input_shape"]
    m = math.tanh(g * u) / g
    d = p["self_gain"] * math.exp(1.2 * math.tanh(p["self_modulation"] * m))
    w2 = p["frequency"] ** 2 * math.exp(1.6 * math.tanh(p["frequency_gain"] * m))
    rate = p["recovery_rate"]
    drive = (w2 + rate * d / 3) * 0.995 * math.tanh(p["tilt"] + p["tilt_gain"] * m)
    low, high = -1.0, 1.0
    for _ in range(60):
        mid = (high + low) / 2
        if w2 * mid + rate * d * mid**3 / 3 < drive:
            low = mid
        else:
            high = mid
    x = (low + high) / 2
    v = -d * x * (1 - x * x / 3) - rate * x
    y = field((m, x, v, 0), u, params)[3] / p["output_rate"]
    return dict(
        zip(
            ("m", "x", "v", "y", "trace", "determinant"),
            map(float, (m, x, v, y, d * (1 - x * x), w2 + rate * d * x * x)),
            strict=True,
        )
    )


def replay(e: Event, params, factor: int, *, cut=False) -> np.ndarray:
    """Pure scalar RK4, split at every corner, independent of the optimizer."""
    grid, ends = mesh(e, STEP, factor)
    out = [float(e.y[0])]
    state = (0.0, params[10], params[11], out[0])

    def add(delta, scale):
        return tuple(v + scale * q for v, q in zip(state, delta, strict=True))

    for i, (dt, u, w) in enumerate(grid.tolist()):
        a = field(state, u, params, cut=cut)
        b = field(add(a, dt / 2), (u + w) / 2, params, cut=cut)
        c = field(add(b, dt / 2), (u + w) / 2, params, cut=cut)
        f = field(add(c, dt), w, params, cut=cut)
        state = add(
            tuple(v + 2 * z + 2 * r + s for v, z, r, s in zip(a, b, c, f, strict=True)),
            dt / 6,
        )
        if not all(math.isfinite(v) for v in state):
            raise ValueError("Nonfinite oscillator trajectory")
        if i == ends[len(out) - 1]:
            out.append(state[-1])
    return np.array(out)


def checked(e: Event, params) -> tuple[np.ndarray, float]:
    """Issue a fixed-grid curve only after a mesh-consistency check."""
    y = replay(e, params, 8)
    for factor in [4, 16]:
        gap = float(np.max(abs(y - replay(e, params, factor))))
        if gap <= 1e-5:
            return y, gap
    raise ValueError("No agreement of oscillator grids")
