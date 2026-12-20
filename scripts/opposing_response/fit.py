"""Match vector fields on fitting histories, then continue to a new autonomous ODE."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from scripts.orion_cycles import oscillator as previous
from scripts.orion_feedback.dynamics import STEP, mesh
from scripts.orion_stability.shoot import Shooting
from scripts.readout_mesh import resolution

from .field import HIGH, LOW, NAMES, QUICK, field

LIFT = 0.75
# Same number of fit evaluations for both choices.
PATH = ((0.25, 52), (0.5, 52), (0.75, 64), (0.92, 92), (1.0, 280))


def _project(design, state, derivative, speed, rate, bounds):
    """Use an approximate inverse tanh only for an initial point."""
    best = None
    rates = np.unique(np.clip(rate * 2.0 ** np.arange(-2, 4), *bounds[0]))
    for r in rates:
        shift = state + derivative / (speed * r)
        pseudo = np.arctanh(np.clip(shift, -0.99, 0.99))
        p = lsq_linear(design, pseudo, bounds=bounds[1]).x
        predicted = speed * r * (np.tanh(design @ p) - state)
        loss = float(np.mean((predicted - derivative) ** 2))
        if best is None or loss < best[0]:
            best = (loss, r, p)
    return best


def seed(events, old, fast):
    """Rescale both hidden responses and estimate local signed coupling rates."""
    z = np.vstack([resolution.replay("cycle", e, old, 8) for e in events])
    u = np.concatenate([e.u[1:] for e in events])
    m, x, v, _ = z.T
    _, dx, dv, _ = previous.field(z.T, u, old, np)
    x, v = LIFT * x, LIFT * v
    speed = 1 + old[18] * (m * old[9]) ** 2
    q = np.tanh(old[9] * u) / old[9] - m
    p = np.r_[old[:19], np.zeros(4)]
    p[[10, 11]] *= LIFT
    p[[14, 17]] /= LIFT
    p[list(QUICK)] = 0.0
    approx = []
    for rate, ix, design, state, d in (
        (2, [4, 5, 6, 8, 7], np.column_stack([x, -v, np.ones_like(x), m, q]), x, dx),
        (3, [19, 20, 21, 22], np.column_stack([x, np.ones_like(x), m, q]), v, dv),
    ):
        if not fast:
            ix = ix[:-1]
            design = design[:, :-1]
        err, r, c = _project(
            design,
            state,
            d * LIFT,
            speed,
            old[rate],
            ((LOW[rate], HIGH[rate]), (LOW[ix], HIGH[ix])),
        )
        p[rate] = r
        p[ix] = c
        approx.append(err)
    return {"point": np.clip(p, LOW, HIGH).tolist(), "derivative_mse": approx}


@lru_cache(maxsize=5)
def _kernel(length):
    import casadi as ca

    n = len(NAMES)
    z = ca.SX.sym("z", 4)
    jac = ca.SX.sym("jac", 4, n)
    p = ca.SX.sym("p", n)
    segment = ca.SX.sym("segment", 6 + len(previous.NAMES))
    dt, a, b, reset, y0, mix, *old = ca.vertsplit(segment)
    x = ca.if_else(reset, ca.vertcat(0.0, p[10], p[11], y0), z)

    def rhs(q, u):
        m, A, V, y = ca.vertsplit(q)
        # Use the new memory and observation throughout. Only the two
        # internal rates change family during continuation.
        old_terms = previous.field((m, A / LIFT, V / LIFT, y), u, old, ca)
        dm, dA, dV, dy = field((m, A, V, y), u, ca.vertsplit(p), ca)
        return ca.vertcat(
            dm,
            mix * dA + (1 - mix) * LIFT * old_terms[1],
            mix * dV + (1 - mix) * LIFT * old_terms[2],
            dy,
        )

    A = rhs(x, a)
    B = rhs(x + dt * A / 2, (a + b) / 2)
    C = rhs(x + dt * B / 2, (a + b) / 2)
    D = rhs(x + dt * C, b)
    nxt = x + dt * (A + 2 * B + 2 * C + D) / 6
    tangent = ca.jacobian(nxt, p) + ca.jacobian(nxt, z) @ ca.if_else(reset, 0.0, jac)
    step = ca.Function(
        "advance",
        [ca.vertcat(z, ca.vec(jac)), p, segment],
        [ca.vertcat(nxt, ca.vec(tangent)), ca.horzcat(nxt[-1], tangent[-1, :]).T],
    )
    point = ca.MX.sym("p", n)
    signal = ca.MX.sym("s", segment.numel(), length)
    _, values = step.mapaccum(length)(ca.DM.zeros(4 * (1 + n)), point, signal)
    return ca.Function("rollout", [point, signal], [ca.densify(values)])


class Continuation(Shooting):
    def __init__(self, events, old, factor=1):
        grids = []
        ends = []
        self.times = []
        y = []
        n = 0
        for e in events:
            grid, idx = mesh(e, STEP, factor)
            signal = np.zeros((len(grid), 6 + len(old)))
            signal[:, :3] = grid
            signal[0, 3:5] = 1.0, e.y[0]
            signal[:, 5] = 1.0
            signal[:, 6:] = old
            grids.append(signal)
            ends.append(n + idx)
            n += len(grid)
            y.append(e.y[1:])
            self.times.append((e.t[1:] - e.t[0]) / (e.t[-1] - e.t[0]))
        self.signals = np.vstack(grids)
        self.ends = np.concatenate(ends)
        self.y = np.concatenate(y)
        self.w = self.weights(1.0)
        self.point = np.empty(len(NAMES))
        self.values = np.empty((n, len(NAMES) + 1))
        self.kernel = _kernel(n)
        self.handle, self.run = self.kernel.buffer()
        self.handle.set_arg(0, memoryview(self.point))
        self.handle.set_arg(1, memoryview(self.signals.ravel()))
        self.handle.set_res(0, memoryview(self.values.ravel()))


def refine(sim: Continuation, point, fast, mix, cap, *, locked=False):
    """Transition stages are warm starts only. No parent term survives at mix=1."""
    if not 0 < mix <= 1:
        raise ValueError("Invalid continuation weight")
    sim.signals[:, 5] = mix
    indices = [
        i
        for i in range(len(point))
        if (fast or i not in QUICK) and (i != 1 or not locked)
    ]
    p = np.array(point, dtype=float)
    if not fast:
        p[list(QUICK)] = 0.0
    mem = {"bad": 0}

    def residual(values):
        p[indices] = values
        try:
            out, jac = sim.evaluate(p)
        except (ArithmeticError, ValueError):
            mem["bad"] += 1
            mem["jac"] = np.zeros((len(sim.y), len(indices)))
            return np.full(len(sim.y), 1e20)
        mem["jac"] = sim.w[:, None] * jac[:, indices]
        return sim.w * (out - sim.y)

    result = least_squares(
        residual,
        p[indices],
        jac=lambda _: mem["jac"],
        bounds=(LOW[indices], HIGH[indices]),
        x_scale="jac",
        max_nfev=cap,
        ftol=1e-9,
    )
    p[indices] = result.x
    return {
        "point": p.tolist(),
        "mix": mix,
        "bad": mem["bad"],
        "evaluations": int(result.nfev),
        "converged": bool(result.success),
        "loss": float(sim.loss(p)),
    }
