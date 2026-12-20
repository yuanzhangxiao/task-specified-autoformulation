"""Deterministic response fitting with bounded analytic shooting sensitivities."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from scripts.forecast_all.reference import _filters

from .data import Event
from .dynamics import HIGH, LOW, NAMES, STEP, mesh, rhs


@lru_cache(maxsize=4)
def _kernel(count: int):
    """Propagate states and variational equations across an arbitrary list of events."""
    import casadi as ca

    n = len(NAMES)
    x = ca.SX.sym("x", 4)
    p = ca.SX.sym("p", n)
    s = ca.SX.sym("s", 4, n)
    knots = ca.SX.sym("knots", 5)
    h, u, v, first, y0 = ca.vertsplit(knots)
    initial = ca.vertcat(0, p[9], p[10], y0)
    x0 = ca.if_else(first, initial, x)

    def field(z, w):
        return ca.vertcat(*rhs(ca.vertsplit(z), w, ca.vertsplit(p), ca.tanh))

    a = field(x0, u)
    b = field(x0 + 0.5 * h * a, (u + v) * 0.5)
    c = field(x0 + 0.5 * h * b, (u + v) * 0.5)
    d = field(x0 + h * c, v)
    end = x0 + (h / 6) * (a + 2 * (b + c) + d)
    grad = ca.jacobian(end, x) @ ca.if_else(first, 0, s) + ca.jacobian(end, p)
    step = ca.Function(
        "step",
        [ca.vertcat(x, ca.vec(s)), p, knots],
        [ca.vertcat(end, ca.vec(grad)), ca.horzcat(end[3], grad[3, :]).T],
    )
    w = ca.MX.sym("p", n)
    signals = ca.MX.sym("signals", 5, count)
    _, out = step.mapaccum(count)(ca.DM.zeros(4 * (n + 1)), w, signals)
    return ca.Function("residual", [w, signals], [ca.densify(out)])


class Rollout:
    """A step never spans a knot. Reinitialize at event boundaries only."""

    def __init__(self, data: list[Event], factor: int = 1):
        blocks = []
        ends = []
        weights = []
        actual = []
        offset = 0
        for e in data:
            grid, samples = mesh(e, STEP, factor)
            block = np.zeros((len(grid), 5))
            block[:, :3] = grid
            block[0, 3:] = [1.0, e.y[0]]
            blocks.append(block)
            ends.append(samples + offset)
            offset += len(grid)
            weights.append(np.full(len(samples), 1 / np.sqrt(len(data) * len(samples))))
            actual.append(e.y[1:])
        self.indices = np.concatenate(ends)
        self.weight = np.concatenate(weights)
        self.y = np.concatenate(actual)
        self.signals = np.vstack(blocks)
        self.params = np.empty(len(NAMES))
        self.buffer = np.empty((offset, 1 + len(NAMES)))
        self._function = _kernel(offset)
        self._buf, self._run = self._function.buffer()
        self._buf.set_arg(0, memoryview(self.params))
        self._buf.set_arg(1, memoryview(self.signals.ravel()))
        self._buf.set_res(0, memoryview(self.buffer.ravel()))

    def evaluate(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.params[:] = p
        self._run()
        if self._buf.ret():
            raise ValueError("Unsuccessful shooting integration")
        out = self.buffer[self.indices]
        if not np.isfinite(out).all() or np.max(np.abs(out)) > 1e30:
            raise ValueError("Nonfinite or numerically unresolved training trial")
        return out[:, 0], out[:, 1:]


def _derivatives(e: Event) -> tuple[np.ndarray, np.ndarray]:
    dt = np.diff(e.t)
    if len(dt) >= 6 and np.allclose(dt, dt[0], atol=0.0, rtol=1e-8):
        return (
            savgol_filter(e.y, 7, 4, deriv=1, delta=dt[0]),
            savgol_filter(e.y, 7, 4, deriv=2, delta=dt[0]),
        )
    dy = np.gradient(e.y, e.t, edge_order=2)
    return dy, np.gradient(dy, e.t, edge_order=2)


def _filter(t, x, rate):
    return np.r_[0.0, _filters(t, x[:, None], 1 / rate)[:, 0]]


def seed(data: list[Event], ky: float, nu: float) -> np.ndarray:
    """Invert a provisional output law, project the activator onto its rate terms."""
    km = 4.0
    deriv = [_derivatives(e) for e in data]
    drives = [dy + ky * e.y for e, (dy, _) in zip(data, deriv, strict=True)]
    all_drives = np.concatenate(drives)
    offset = 0.5 * (all_drives.max() + all_drives.min())
    amp = max(0.525 * np.ptp(all_drives), 0.3)
    starts = []
    terms = []
    rates = []
    for e, drive, (dy, ddy) in zip(data, drives, deriv, strict=True):
        a = np.arctanh((drive - offset) / amp)
        starts.append(a[0])
        m = _filter(e.t, e.u, km)
        w = np.maximum(1 - ((drive - offset) / amp) ** 2, 0.1)
        # First-order recovery is linear conditional on this inferred activation.
        terms.append(
            np.column_stack(
                [
                    np.ones_like(a),
                    a,
                    a * a,
                    -(a**3),
                    -_filter(e.t, a, nu) / nu,
                    -np.exp(-nu * e.t),
                    m,
                    -_filter(e.t, m, nu) / nu,
                ]
            )
            * w[:, None]
            / np.sqrt(len(a))
        )
        rates.append((ddy + ky * dy) / (amp * np.sqrt(len(a))))
    b, g, q, d, c, r0, j, r = np.linalg.lstsq(
        np.vstack(terms), np.concatenate(rates), rcond=1e-9
    )[0]
    p = np.array(
        [
            km,
            ky,
            b,
            g,
            q,
            max(d, 0.04),
            max(c, 0.2),
            nu,
            j,
            np.mean(starts),
            r0,
            r,
            amp,
            offset,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    )
    return np.clip(p, LOW, HIGH)


def refine(
    sim: Rollout, p: np.ndarray, free: list[int], cap: int
) -> tuple[np.ndarray, dict]:
    """Retain the best finite complete rollout even at the evaluation limit."""
    best = np.inf
    kept = None
    invalid = 0
    cache = {}

    def value(x):
        nonlocal best, kept, invalid
        trial = p.copy()
        trial[free] = x
        try:
            y, jac = sim.evaluate(trial)
        except ValueError:
            invalid += 1
            cache["jac"] = np.zeros((len(sim.y), len(free)))
            return np.full_like(sim.y, 1e8)
        residual = (y - sim.y) * sim.weight
        cache["jac"] = jac[:, free] * sim.weight[:, None]
        loss = float(residual @ residual)
        if loss < best:
            best, kept = loss, trial
        return residual

    result = least_squares(
        value,
        p[free],
        lambda _: cache["jac"],
        bounds=(LOW[free], HIGH[free]),
        max_nfev=cap,
        x_scale="jac",
        ftol=1e-7,
    )
    if kept is None:
        return p, {
            "loss": None,
            "converged": False,
            "rejected": invalid,
            "status": "no_finite_trial",
            "evaluations": int(result.nfev),
        }
    return kept, {
        "loss": best,
        "converged": bool(result.success and np.array_equal(kept[free], result.x)),
        "status": str(result.message),
        "optimality": float(result.optimality),
        "evaluations": int(result.nfev),
        "rejected": invalid,
        "active_bounds": [
            NAMES[i] for i, v in zip(free, result.active_mask, strict=True) if v
        ],
    }
