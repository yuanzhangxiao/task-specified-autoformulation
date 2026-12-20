"""Causal two-output graph, nonlinear activation and end-to-end fitting.

x and y are the incremental responses relative to the input-neutral model.
Changing x changes the simulated drive of y. Changing y is propagated through
the original links, including any delayed return path from y to x.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares

from . import anchors, waves


def parameters(g):
    table = [
        ("fast_rate", 2.0, 150.0),
        ("slow_rate", 0.5, 60.0),
        ("early", 0.0, 100.0),
        ("late", 0.0, 100.0),
        ("lag_rate", 0.5, 125.0),
        ("response_rate", 0.5, 125.0),
        ("level", 0.0, 10.0),
        ("rise", 0.0, 2.0),
    ]
    if g["interact"]:
        table += [("quadratic", 0.0, 5.0), ("rise_by_level", 0.0, 2.0)]
    if g.get("intermediate") and g["slow"] > 1:
        table.append(("mid_fraction", 0.0, 1.0))
    if g.get("speed"):
        table += [("modulate", -0.85, 3.0)]
    if g.get("adapt") in ("routing", "feedback"):
        table += [("activation", -0.8, 4.0), ("diversion", 0.0, 10.0)]
    elif g.get("adapt"):
        table += [("activation", -0.8, 4.0), ("release", -0.8, 4.0)]
    return table


def count(g):
    return len(g["names"]) + g["depth"] + g["slow"] + 1


def _field(g, z, input_, p, sqrt, tanh):
    """The identical directed graph for numerical and symbolic evaluation."""
    a = g["matrix"]
    n = len(a)
    x, y = z[:2]
    fast = z[n : n + g["depth"]]
    slow = z[n + g["depth"] : -1]
    h = z[-1]
    ka, kb, early, late, kh, ky, primary, change = p[:8]
    bypass = 0.0
    if g.get("adapt") in ("routing", "feedback"):
        trigger = slow[-1] if g["adapt"] == "routing" else h * tanh(100.0 * h)
        ka = ka * (1.0 + p[-2] * tanh(trigger))
        bypass = tanh(p[-1] * trigger)
    elif g.get("adapt"):
        ka = ka * (1.0 + p[-2] * tanh(sum(slow)))
        kb = kb * (1.0 + p[-1] * tanh(fast[-1]))
    if g.get("speed"):
        source = {
            "stored": sum(slow),
            "last": slow[-1],
            "lag": h * tanh(100 * h),
            "level": x * tanh(100 * x),
        }[g["speed"]]
        kb = kb * (1.0 + p[-3 if g.get("adapt") else -1] * tanh(source))
    fast_flow = [ka * s for s in fast]
    slow_flow = [kb * s for s in slow]
    rates = [
        sum(v * w for v, w in zip(row, z[:n], strict=True) if v != 0.0) for row in a
    ]
    mid = 0.0
    if g.get("intermediate") and g["slow"] > 1:
        mid = p[10 if g["interact"] else 8]
    rates[0] += (early + late * bypass) * fast_flow[-1] + late * (
        mid * slow_flow[0] + (1.0 - mid) * slow_flow[-1]
    )
    # Saturation limits the loop gain for large new inputs. The smooth
    # rising-rate gate is zero at rest and has no derivative input.
    cx, cv = g["cap"]
    level = x / sqrt(1.0 + (x / cx) ** 2)
    v = rates[0]
    up = 0.5 * v * (1.0 + tanh(v / (0.001 * cv)))
    rise = up / sqrt(1.0 + (up / cv) ** 2)
    target = primary * level
    if g["interact"]:
        target += p[8] * level**2
        change += p[9] * level
    rates[1] += -a[1][1] * y + ky * (h + change * rise - y)
    flow = [input_, *fast_flow, *slow_flow]
    transit = [left - right for left, right in pairwise(flow)]
    transit[len(fast)] -= bypass * fast_flow[-1]
    return [*rates, *transit, kh * (target - h)]


def rhs(g, state, input_, param):
    """Explicit RHS for independent simulation on normalized time."""
    return np.array(_field(g, state, input_, param, np.sqrt, np.tanh), float)


def vector(g, fitted):
    if set(fitted) != {key for key, _, _ in parameters(g)}:
        raise ValueError("Parameter set differs")
    p = []
    for k, lo, hi in parameters(g):
        if not lo <= fitted[k] <= hi:
            raise ValueError("Parameter outside limits")
        p.append(fitted[k])
    return np.array(p)


def _step(g, tangent):
    import casadi as ca

    z = ca.SX.sym("z", count(g))
    p = ca.SX.sym("p", len(parameters(g)))
    controls = ca.SX.sym("u", 4)
    reset, dt, lo, hi = ca.vertsplit(controls)

    def rhs(x, v):
        return ca.vertcat(
            *_field(g, ca.vertsplit(x), v, ca.vertsplit(p), ca.sqrt, ca.tanh)
        )

    w = ca.if_else(reset, 0, z)
    mid = (lo + hi) / 2.0
    a = rhs(w, lo)
    b = rhs(w + 0.5 * dt * a, mid)
    c = rhs(w + 0.5 * dt * b, mid)
    d = rhs(w + dt * c, hi)
    end = w + dt / 6.0 * (a + 2 * b + 2 * c + d)
    output = end[:2]
    if tangent:
        delta = ca.SX.sym("s", z.numel(), p.numel())
        jac = ca.jacobian(end, z) @ delta + ca.jacobian(end, p)
        output = ca.vec(ca.horzcat(output, jac[:2, :]))
        z = ca.vertcat(z, ca.vec(delta))
        end = ca.vertcat(end, ca.vec(jac))
    return ca.Function("integrate", [z, p, controls], [end, output])


def _mesh(events, d, factor, rate):
    intervals = []
    ids = []
    offset = 0
    for e in events:
        t = (np.asarray(e["time"]) - e["time"][0]) / d["duration"]
        v = waves.stimuli(d, [e])[0]
        if not np.all(np.diff(t) > 0.0):
            raise ValueError("Expected increasing time")
        steps = (
            np.maximum(1, np.ceil(np.diff(t) * 2.0 * rate - 1.0e-9).astype(int))
            * factor
        )
        if np.sum(steps) > 2_000_000:
            raise ValueError("Excessive resolution")
        from_idx = np.repeat(np.arange(len(steps)), steps)
        dt = np.diff(t) / steps
        last = np.cumsum(steps)
        q = np.arange(last[-1]) + 1
        fraction = (q - last[from_idx] + steps[from_idx]) / steps[from_idx]
        values = np.r_[v[0], v[from_idx] + np.diff(v)[from_idx] * fraction]
        intervals.append(
            np.column_stack([q == 1, dt[from_idx], values[:-1], values[1:]])
        )
        ids.append(offset + last - 1)
        offset += last[-1]
    return np.vstack(intervals), ids


class Integrator:
    def __init__(self, g, driver, events, *, factor=1, tangent=False):
        import casadi as ca

        if not isinstance(factor, int) or not 1 <= factor <= 32 or not events:
            raise ValueError("Invalid resolution or no events")
        max_rate = max(hi for k, _, hi in parameters(g) if k.endswith("_rate"))
        linear_rate = np.max(np.abs(np.linalg.eigvals(g["matrix"])))
        rows, idx = _mesh(events, driver, factor, max(max_rate, linear_rate))
        step = _step(g, tangent)
        params = ca.MX.sym("p", len(parameters(g)))
        controls = ca.MX.sym("steps", 4, len(rows))
        _, data = step.mapaccum(len(rows))(
            ca.DM.zeros(step.size1_in(0)), params, controls
        )
        self.operator = ca.Function("run", [params, controls], [ca.densify(data)])
        self.buf, self.run = self.operator.buffer()
        self.args = np.empty(params.numel())
        self.grid = np.ascontiguousarray(rows)
        self.out = np.empty((len(rows), data.size1()))
        self.buf.set_arg(0, memoryview(self.args))
        self.buf.set_arg(1, memoryview(self.grid.ravel()))
        self.buf.set_res(0, memoryview(self.out.ravel()))
        self.index = idx
        self.tangent = tangent

    def __call__(self, p):
        self.args[:] = p
        self.run()
        if (
            self.buf.ret()
            or not np.isfinite(self.out).all()
            or np.max(np.abs(self.out)) > 1.0e30
        ):
            raise ArithmeticError("Unresolved transfer at this grid")
        return [
            self.out[i].reshape(len(i), -1, 2).transpose(0, 2, 1) for i in self.index
        ]


def predict(g, p, driver, events, off, names, factor=4):
    """Propagate the generated contribution and add the frozen neutral response."""
    op = Integrator(g, driver, events, factor=factor)
    result = []
    for base, y in zip(off, op(p), strict=True):
        change = np.vstack([np.zeros(2), y[:, :, 0]]) * np.array(g["units"])
        out = {k: (base[k] + change[:, g["names"].index(k)]).tolist() for k in names}
        result.append(out)
    return result


def fit(
    candidate,
    problem,
    rows,
    *,
    budget=60,
    adapt=False,
    factor=1,
    extra=0.0,
    intermediate=False,
    speed=None,
):
    """Re-estimate rates and gains jointly by whole-event rollout with tangents."""
    g = candidate["graph"] | {
        "adapt": adapt,
        "intermediate": intermediate,
        "speed": speed,
    }
    start = candidate["start"] + ([0.2] if intermediate and g["slow"] > 1 else [])
    start += [0.0] if speed else []
    meta = parameters(g)
    bounds = np.array([p[1:] for p in meta]).T
    x = np.clip(
        np.array(
            start
            + ([0.0, 0.5 if adapt in ("routing", "feedback") else 0.0] if adapt else [])
        ),
        *bounds,
    )
    take = np.any(problem.pools.m, axis=1)
    active = [r for flag, r in zip(take, rows, strict=True) if flag]
    operator = Integrator(g, problem.d, active, tangent=True, factor=factor)
    idx = [g["first"], 1 - g["first"]]
    signs = np.sign(g["units"])
    truth = problem.rhs[take][:, :, idx] * signs
    weights = problem.w[idx]
    points = anchors.Anchors(problem, active, idx) if extra else None
    last = {}
    calls = 0
    failures = 0

    def evaluate(p):
        nonlocal calls, failures
        if last and np.array_equal(last["p"], p):
            return last["value"]
        calls += 1
        try:
            sim = np.stack(operator(p))
            sim[:, :, :, 0] -= truth[:, 1:]
            changes = np.diff(sim, axis=1, prepend=np.zeros_like(sim[:, :1]))
            out = np.concatenate([sim, changes * weights[:, None]], axis=1).reshape(
                -1, len(p) + 1
            )
            if extra:
                out = np.vstack((out, extra * points.block(sim)))
        except ArithmeticError:
            failures += 1
            add = (
                0 if points is None or points.rows is None else len(points.weights) * 2
            )
            out = np.full((truth[:, 1:].size * 2 + add, len(p) + 1), 1.0e20)
        last.update(p=p, value=out)
        return out

    ans = least_squares(
        lambda p: evaluate(p)[:, 0],
        x,
        jac=lambda p: evaluate(p)[:, 1:],
        bounds=bounds,
        max_nfev=budget,
        x_scale="jac",
        ftol=1.0e-8,
        xtol=1.0e-8,
    )
    p = dict(zip([s[0] for s in meta], ans.x.tolist(), strict=True))
    return {
        "graph": g,
        "coefficients": p,
        "anchored": bool(extra),
        "objective": float(np.mean(ans.fun**2) * 2),
        "calls": calls,
        "failures": failures,
        "converged": bool(ans.success),
    }
