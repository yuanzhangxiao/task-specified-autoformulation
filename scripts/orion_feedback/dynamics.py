"""Analysis and integration of a forced activator with slow opposing feedback."""

from __future__ import annotations

import math

import numpy as np

from .data import Event

# Coordinates are dimensionless in units computed by data.prepare.
NAMES = (
    "memory_rate",
    "output_rate",
    "bias",
    "linear",
    "quadratic",
    "damping",
    "recovery_gain",
    "recovery_rate",
    "drive",
    "activation0",
    "recovery0",
    "recovery_drive",
    "amplitude",
    "offset",
    "curvature",
    "modulation",
    "innovation",
    "recovery_read",
    "memory_read",
)
LOW = np.array(
    [
        0.02,
        0.01,
        -12,
        -5,
        -6,
        0.008,
        0.02,
        0.02,
        -25,
        -6,
        -10,
        -30,
        0.3,
        -3,
        -10,
        -6,
        -10,
        -3,
        -3,
    ]
)
HIGH = np.array([22, 5, 12, 12, 6, 12, 60, 8, 25, 6, 10, 30, 6, 3, 10, 6, 10, 3, 3])
STEP = 1 / 32
MAX_STEPS = 200_000


def mesh(e: Event, step: float, factor: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Split at every input knot, including on irregular or very coarse schedules."""
    dt = np.diff(e.t)
    counts = np.maximum(1, np.ceil(dt / step)) * factor
    if not np.isfinite(counts.sum()) or counts.sum() > MAX_STEPS:
        raise ValueError("Integration grid exceeds the per-event work bound")
    counts = counts.astype(int)
    ends = counts.cumsum() - 1
    h = np.repeat(dt / counts, counts)
    u = np.interp(np.arange(len(h) + 1), np.r_[0, ends + 1], e.u)
    return np.column_stack([h, u[:-1], u[1:]]), ends


def rhs(x, u, p, tanh=math.tanh):
    """Normalized ODE shared by symbolic differentiation and scalar replay."""
    m, a, r, y = x
    (km, ky, b, linear, q, d, c, v, g, _, _, j, A, B, E, F, G, H, read_m) = p
    return (
        km * (u - m),
        b
        + (linear + (q - d * a) * a) * a
        - r
        + g * m
        + E * m * m
        + F * m * a
        + G * (u - m),
        c * a - v * r + j * m,
        B + A * tanh(a + H * r + read_m * m) - ky * y,
    )


def replay(e: Event, params: list, *, step: float, factor: int = 1) -> np.ndarray:
    """Independent scalar integration, with no observed output after the start."""
    grid, ends = mesh(e, step, factor)
    state = (0.0, params[9], params[10], float(e.y[0]))
    values = [state[3]]
    for i, (h, u, w) in enumerate(grid.tolist()):
        mid = (u + w) / 2
        a = rhs(state, u, params)
        b = rhs(
            tuple(z + h * k / 2 for z, k in zip(state, a, strict=True)), mid, params
        )
        c = rhs(
            tuple(z + h * k / 2 for z, k in zip(state, b, strict=True)), mid, params
        )
        d = rhs(tuple(z + h * k for z, k in zip(state, c, strict=True)), w, params)
        state = tuple(
            z + h / 6 * (f + 2 * g + 2 * j + k)
            for z, f, g, j, k in zip(state, a, b, c, d, strict=True)
        )
        if any(not math.isfinite(z) or abs(z) > 1e8 for z in state):
            raise ValueError("Unresolved state on replay")
        if i == ends[len(values) - 1]:
            values.append(state[3])
    return np.array(values)


def paired_replay(e: Event, params: list) -> tuple[np.ndarray, float]:
    """Keep only finite, mesh-consistent forecasts. Never clip a response."""
    # The returned grid depends only on each interval, never on a future corner.
    fine = replay(e, params, step=STEP, factor=8)
    for factor in (4, 16):
        check = replay(e, params, step=STEP, factor=factor)
        gap = float(np.max(np.abs(fine - check)))
        if gap <= 1e-5:
            return fine, gap
    raise ValueError("Forecast did not agree on distinct grids")
