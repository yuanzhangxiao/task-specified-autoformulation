"""An independent integration check for matched control, input and clamped traces."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.integrate import solve_ivp

from . import clamp, observation

RTOL = 1e-10
ATOL = 1e-12


def knots(clock: np.ndarray, signals: np.ndarray) -> np.ndarray:
    """Restart the adaptive method at changes of slope. Keep all knots for lookup."""
    if (
        clock.ndim != 1
        or len(clock) < 2
        or signals.ndim != 2
        or signals.shape[1] != len(clock)
        or not np.isfinite(clock).all()
        or not np.isfinite(signals).all()
        or (np.diff(clock) <= 0).any()
    ):
        raise ValueError("Unusable drive")
    d = np.diff(signals) / np.diff(clock)
    # Ignore only arithmetic roundoff in the restart detection. The forcing
    # itself still uses the exact supplied breakpoints and linear interpolation.
    tol = 128 * np.finfo(float).eps * np.maximum(1.0, abs(d).max(axis=1, keepdims=True))
    cut = (abs(np.diff(d)) > tol).any(axis=0)
    return np.r_[0, np.flatnonzero(cut) + 1, len(clock) - 1]


def interpolate(grid, signals, x):
    pos = min(len(grid) - 2, max(0, int(np.searchsorted(grid, x) - 1)))
    a = (x - grid[pos]) / (grid[pos + 1] - grid[pos])
    return signals[:, pos] + (signals[:, pos + 1] - signals[:, pos]) * a


def trace(rhs, initial, clock, signals, steps):
    """Solve all three trajectories in one stack. No measured target is a forcing."""
    cuts = knots(clock, signals)
    q = np.arange(1, steps + 1) / steps
    dense = (clock[:-1, None] + np.diff(clock)[:, None] * q).ravel()
    dense[steps - 1 :: steps] = clock[1:]
    points = []
    state = initial

    def fun(a, x):
        u = interpolate(clock, signals, a)
        return np.asarray(rhs(x, u, 0)).ravel()

    for left, right in pairwise(cuts):
        x = dense[left * steps : right * steps]
        path = solve_ivp(
            fun,
            (clock[left], clock[right]),
            state,
            t_eval=x,
            method="DOP853",
            rtol=RTOL,
            atol=ATOL,
            # Keep dense interpolation within one original observation interval.
            max_step=float(np.min(np.diff(clock[left : right + 1]))),
        )
        if not path.success or np.shape(path.y) != (len(initial), len(x)):
            raise ArithmeticError("Adaptive integration did not finish")
        points.append(path.y)
        state = path.y[:, -1]
    return np.hstack(points)


def simulate(
    f: observation.Field, sch: clamp.Schedule, actor: str, target: str, steps: int
):
    """Compute the original observation from the integrated state and drive."""
    if actor == target or steps < 1:
        raise ValueError("Invalid control")
    s = f.system
    rhs, read = observation.kernels(f, (actor,))
    n = s.x.numel()
    j = s.y.index(target)
    cases = []
    for pair, on, off in zip(
        sch.pairs, np.split(sch.on, sch.cuts), np.split(sch.off, sch.cuts), strict=True
    ):
        if not np.array_equal(
            s.start[:, pair.off], s.start[:, pair.on]
        ) or not np.array_equal(s.delta[on], s.delta[off]):
            raise ValueError("Mismatched starts or times")
        start = np.tile(s.start[:, pair.on], 3)
        clock = np.r_[0.0, np.cumsum(s.delta[on])]
        u0 = np.vstack((s.left[:, off], s.left[:, on]))
        u1 = np.vstack((s.right[:, off], s.right[:, on]))
        u = np.column_stack((u0[:, 0], u1))
        if not np.array_equal(u[:, :-1], u0):
            raise ValueError("Inconsistent forcing")
        states = trace(rhs, start, clock, u, steps).reshape((3, n, -1))
        if s.observation is None:
            obs = states[:, : s.measured]
        else:
            dense = (
                u0[:, :, None]
                + (u1 - u0)[:, :, None] * (np.arange(1, steps + 1) / steps)
            ).reshape(len(u), -1)
            uc, ux = np.split(dense, 2, axis=0)
            # Map a bounded block of abscissas per call.
            apply = read.map(steps)
            obs = np.array(
                [
                    np.hstack(
                        [
                            np.asarray(
                                apply(value[:, k : k + steps], v[:, k : k + steps])
                            )
                            for k in range(0, value.shape[1], steps)
                        ]
                    )
                    for value, v in zip(states, (uc, ux, ux), strict=True)
                ]
            )
        flags = tuple(
            observation.issues(f, x, y) for x, y in zip(states, obs, strict=True)
        )
        y0 = np.full(3, f.mesh.batch.initials[j, pair.on])
        measured = np.column_stack((y0, obs[:, j, steps - 1 :: steps])) * f.mesh.unit[j]
        cases.append(observation.Paths(measured, flags))
    return cases
