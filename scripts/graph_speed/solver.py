"""Forward sensitivities of the RK4 flow on public input knots."""

from __future__ import annotations

import numpy as np


def mesh(graph, requests, factor):
    controls = []
    index = []
    start = 0
    if factor not in (1, 2, 4, 8, 16) or not requests:
        raise ValueError("Check requests and mesh")
    for r in requests:
        t, y, u = graph.bindings(r)
        steps = np.maximum(1, np.ceil(np.diff(t) / graph.step - 1e-8)) * factor
        if not 0 < np.sum(steps) < 1000000 or not np.all(np.diff(t) > 0):
            raise ValueError("Bad mesh")
        steps = steps.astype(int)
        ends = steps.cumsum()
        seg = np.repeat(np.arange(len(steps)), steps)
        frac = ((np.arange(len(seg)) + 1 - ends[seg] + steps[seg]) / steps[seg])[
            :, None
        ]
        signal = np.vstack([u[0], u[seg] + np.diff(u, axis=0)[seg] * frac])
        b = np.column_stack(
            (
                (np.diff(t) / steps)[seg],
                np.arange(len(seg)) == 0,
                np.broadcast_to(y, (len(seg), len(y))),
                signal[:-1],
                signal[1:],
            )
        )
        controls.append(b)
        index.append(start + ends - 1)
        start += len(b)
    return np.vstack(controls), index


def step(graph, amendments, n_control, tangent):
    import casadi as ca

    x = ca.SX.sym("x", graph.n)
    z = ca.SX.sym("p", len(graph.free) + len(amendments))
    p = ca.vertsplit(z)
    w = ca.SX.sym("schedule", n_control)
    offset = 2 + len(graph.labels)
    y = graph.start(ca.vertsplit(w[2:offset]), graph.unpack(p))
    seed = ca.if_else(w[1], ca.vertcat(*y), x)
    u = ca.vertsplit(w[offset:])
    a, b = u[: len(u) // 2], u[len(u) // 2 :]
    mid = [(i + j) * 0.5 for i, j in zip(a, b, strict=True)]

    def rate(s, d):
        return ca.vertcat(*graph.equation(ca.vertsplit(s), d, p, amendments, ca))

    dt = w[0]
    one = rate(seed, a)
    two = rate(seed + dt * one / 2, mid)
    three = rate(seed + dt * two / 2, mid)
    four = rate(seed + dt * three, b)
    end = seed + dt * (one + 2 * (two + three) + four) / 6
    out = end[graph.output]
    if tangent:
        j = ca.SX.sym("tangent", graph.n, z.numel())
        sens = ca.jacobian(end, x) @ j + ca.jacobian(end, z)
        x = ca.vertcat(x, ca.vec(j))
        out = ca.vec(ca.horzcat(out, sens[graph.output, :]))
        end = ca.vertcat(end, ca.vec(sens))
    return ca.Function("flow", [x, z, w], [end, out])


class Solver:
    def __init__(self, g, requests, changes, factor=1, tangent=True):
        import casadi as ca

        self.g = g
        self.requests = requests
        self.controls, self.index = mesh(g, requests, factor)
        self.count = len(g.free) + len(changes)
        self.width = self.count + 1 if tangent else 1
        fn = step(g, changes, self.controls.shape[1], tangent)
        self.run = fn.mapaccum(len(self.controls))
        self.start = ca.DM.zeros(fn.size1_in(0))
        self.grid = ca.DM(self.controls.T)

    def __call__(self, point):
        """Return normalized post-start samples and their optional derivatives."""
        if np.shape(point) != (self.count,) or not np.isfinite(point).all():
            raise ValueError("Parameter count differs")
        raw = np.asarray(self.run(self.start, point, self.grid)[1]).T
        if not np.isfinite(raw).all():
            raise ArithmeticError("Diverging prediction or derivative")
        return [
            raw[ix].reshape(len(ix), self.width, -1).transpose(0, 2, 1)
            for ix in self.index
        ]

    def predict(self, p):
        predictions = []
        for r, v in zip(self.requests, self(p), strict=True):
            y = self.g.actual(v[:, :, 0])
            predictions.append({k: [r["initial"][k], *u] for k, u in y.items()})
        return predictions
