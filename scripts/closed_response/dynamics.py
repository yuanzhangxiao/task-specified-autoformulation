"""A loss with one lag, a transport chain and a level/rising-rate response.

Measured levels are genuine dynamical coordinates in this alternative. No
second copy of the parent or counterfactual accumulator is needed. Interactions
are generated from the same transit/activation vocabulary as the split fit.
"""

from __future__ import annotations

import numpy as np

from scripts.forecast_all import issue
from scripts.shape_response import cascade, waves


def dimensions(g):
    return 4 + g["depth"] + g["slow"]


def names(g):
    table = [
        *cascade.parameters(g),
        ("return_rate", 0.05, 120.0),
        ("opposition", 0.0, 80.0),
        ("memory_rate", 0.25, 125.0),
    ]
    for i, where in enumerate(g["ports"]):
        for k in sorted(where):
            if k not in (0, 1):
                raise ValueError("Invalid drive")
            table.append((f"drive{i}_{k}", -500.0, 500.0))
    return table


def vector(g, coefficients):
    if set(coefficients) != {k for k, _, _ in names(g)}:
        raise ValueError("Changed model parameters")
    p = []
    for key, a, b in names(g):
        v = coefficients[key]
        if not a <= v <= b:
            raise ValueError("Coefficient outside the permitted range")
        p.append(v)
    return np.asarray(p)


def _rates(g, x, v, p, sqrt, tanh):
    """Append two temporary expressions to the inner field, then substitute."""
    n = len(cascade.parameters(g))
    a, b, rate = p[n : n + 3]
    dx = -a * x[0] + g["orientation"] * b * x[2] - v[1]
    dy = 0.0
    count = n + 3
    for i, where in enumerate(g["ports"]):
        for j in sorted(where):
            dv = p[count] * v[i + 2]
            if j == 0:
                dx += dv
            else:
                dy += dv
            count += 1
    # The two extra columns supply terms in dX and dY before evaluating the
    # rising-rate nonlinearity. The temporary expressions have no dynamics.
    matrix = [[0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0], *([[0.0] * 5] * 3)]
    flux = cascade._field(
        g | {"matrix": matrix}, [*x[:3], dx, dy, *x[3:]], v[0], p[:n], sqrt, tanh
    )
    return [*flux[:2], rate * (x[1] - x[2]), *flux[5:]]


def rhs(g, x, v, p):
    return np.asarray(_rates(g, list(x), v, list(p), np.sqrt, np.tanh), float)


def _step(g, tangent):
    import casadi as ca

    m = 2 + len(g["ports"])
    n = dimensions(g)
    z = ca.SX.sym("z", n)
    p = ca.SX.sym("p", len(names(g)))
    q = ca.SX.sym("q", 4 + 2 * m)
    args = ca.vertsplit(p)

    def law(x, v):
        return ca.vertcat(
            *_rates(g, ca.vertsplit(x), ca.vertsplit(v), args, ca.sqrt, ca.tanh)
        )

    dt = q[0]
    start = ca.vertcat(q[2:4], ca.DM.zeros(n - 2))
    x = ca.if_else(q[1], start, z)
    u, v = q[4 : 4 + m], q[4 + m :]
    mid = (u + v) / 2
    k1 = law(x, u)
    k2 = law(x + dt * k1 / 2, mid)
    k3 = law(x + dt * k2 / 2, mid)
    k4 = law(x + dt * k3, v)
    end = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    out = end[:2]
    if tangent:
        d = ca.SX.sym("s", n, p.numel())
        jac = ca.jacobian(end, z) @ d + ca.jacobian(end, p)
        out = ca.vec(ca.horzcat(out, jac[:2, :]))
        z = ca.vertcat(z, ca.vec(d))
        end = ca.vertcat(end, ca.vec(jac))
    return ca.Function("one", [z, p, q], [end, out])


def signals(g, e):
    issue.validate(g["layout"], e)
    time = (np.array(e["time"]) - e["time"][0]) / g["driver"]["duration"]
    y0 = (np.asarray([e["initial"][k] for k in g["targets"]]) - g["center"]) / g[
        "units"
    ]
    pulse = waves.stimuli(g["driver"], [e])[0]
    aux = g.get("loss")
    ex = (
        (np.asarray(e["auxiliaries"][aux["name"]]) - aux["origin"]) * aux["weight"]
        if aux
        else np.zeros_like(time)
    )
    w = [
        (np.asarray(e["inputs"][a["name"]]) - a["origin"]) / a["scale"]
        for a in g["external"]
    ]
    return time, y0, np.column_stack([pulse, ex, *w])


def _mesh(g, events, factor):
    if type(factor) is not int or not 1 <= factor <= 32 or not events:
        raise ValueError("Missing request or invalid resolution")
    blocks = []
    keep = []
    offset = 0
    for e in events:
        t, starts, v = signals(g, e)
        steps = np.maximum(1, np.ceil(300 * np.diff(t) - 1e-8).astype(int)) * factor
        if not 0 < np.sum(steps) < 1_000_000:
            raise ValueError("Unresolved grid")
        ids = np.repeat(np.arange(len(steps)), steps)
        last = np.cumsum(steps)
        index = np.arange(len(ids)) + 1
        frac = (index - last[ids] + steps[ids]) / steps[ids]
        values = np.vstack([v[0], v[ids] + np.diff(v, axis=0)[ids] * frac[:, None]])
        controls = np.column_stack(
            [
                (np.diff(t) / steps)[ids],
                index == 1,
                np.broadcast_to(starts, (len(ids), 2)),
                values[:-1],
                values[1:],
            ]
        )
        blocks.append(controls)
        keep.append(offset + last - 1)
        offset += len(ids)
    return np.vstack(blocks), keep


class Solver(cascade.Integrator):
    """Vectorized simulation with exact forward derivatives of each RK step."""

    def __init__(self, g, events, *, factor=1, tangent=False):
        import casadi as ca

        rows, idx = _mesh(g, events, factor)
        step = _step(g, tangent)
        p = ca.MX.sym("p", len(names(g)))
        u = ca.MX.sym("controls", rows.shape[1], len(rows))
        _, data = step.mapaccum(len(rows))(ca.DM.zeros(step.size1_in(0)), p, u)
        self.operator = ca.Function("all_events", [p, u], [ca.densify(data)])
        self.buf, self.run = self.operator.buffer()
        self.args = np.empty(p.numel())
        self.grid = np.ascontiguousarray(rows)
        self.out = np.empty((len(rows), data.size1()))
        self.buf.set_arg(0, memoryview(self.args))
        self.buf.set_arg(1, memoryview(self.grid.ravel()))
        self.buf.set_res(0, memoryview(self.out.ravel()))
        self.index = idx
        self.tangent = tangent


def simulate(model, events, factor=4):
    g = model["graph"]
    p = vector(g, model["coefficients"])
    op = Solver(g, events, factor=factor)
    out = []
    for e, y in zip(events, op(p), strict=True):
        v = np.array(g["center"]) + y[..., 0] * g["units"]
        out.append(
            {
                k: [e["initial"][k], *v[:, j].tolist()]
                for j, k in enumerate(g["targets"])
            }
        )
    return out
