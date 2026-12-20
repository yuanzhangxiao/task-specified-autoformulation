"""Free simulation and first sensitivities for a graph at fixed step resolution.

The only target numbers in the solver inputs are the measured starts. The
symbolic operations are constructed exclusively from the typed port graph.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.integrated_forecast import inputs

from . import ports
from .conditional import MAX_RATE, MIN_RATE


def _step(g: ports.Graph, n: int, substeps: int, tangent: bool):
    import casadi as ca

    keys = g.parameters()
    state = ca.SX.sym("x", 3)
    data = ca.SX.sym("u", 2 * n + 3)
    param = ca.SX.sym("p", len(keys))
    p = dict(zip(keys, ca.vertsplit(param), strict=True))

    def rhs(s, u):
        y, x, q = ca.vertsplit(s)
        h = p.get("shift", 0.0)
        phi = ca.exp(4.0 * (ca.tanh(0.25 * p.get("slope", 0.0) * y + h) - ca.tanh(h)))
        dx = dq = 0.0
        if g.x is None:
            dx = (
                p.get("renewal", 0.0)
                + sum(p[f"source{i}"] * u[i] for i in g.production)
                - (p["source_rate"] + p.get("feedback_rate", 0.0) * phi) * x
            )
        else:
            x = p.get("source_offset", 0.0) + p["source_scale"] * u[g.x]
        if g.q is None:
            ex = q - p["coupling"] * y
            dq = p["exchange_rate"] * (
                sum(p[f"exchange{i}"] * u[i] for i in g.exchange) - ex
            )
        else:
            ex = p["exchange_scale"] * u[g.q]
        dy = (
            p["bias"]
            + sum(p[f"drive{i}"] * u[i] for i in g.supply)
            - p["outflow"] * y
            + ex
            + phi * x
        )
        return ca.vertcat(dy, dx, dq)

    h = data[0] / substeps
    fresh = ca.vertcat(
        data[2], p.get("source_start", 0.0), p.get("exchange_start", 0.0)
    )
    z = ca.if_else(data[1], fresh, state)
    a, b = data[3 : 3 + n], data[3 + n :]
    du = (b - a) / substeps
    for j in range(substeps):
        v = a + j * du
        k1 = rhs(z, v)
        k2 = rhs(z + 0.5 * h * k1, v + 0.5 * du)
        k3 = rhs(z + 0.5 * h * k2, v + 0.5 * du)
        k4 = rhs(z + h * k3, v + du)
        z = z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    if tangent:
        jac = ca.SX.sym("J", 3, len(keys))
        sens = ca.jacobian(z, state) @ jac + ca.jacobian(z, param)
        z = ca.vertcat(z, ca.vec(sens))
        state = ca.vertcat(state, ca.vec(jac))
    return ca.Function("one_step", [state, data, param], [z])


def operator(g: ports.Graph, d: dict, events: list[dict], substeps: int, tangent: bool):
    """Compiled recurrence with independent resets. Return values after t0."""
    if int(substeps) != substeps or not 1 <= substeps <= 32 or not events:
        raise ValueError("Invalid resolution or no requests")
    pieces = []
    for event in events:
        h, u, y = ports.arrays(d, event)
        pieces.append(
            np.column_stack(
                [h, np.arange(len(h)) == 0, np.full(len(h), y), u[:-1], u[1:]]
            )
        )
    raw = np.ascontiguousarray(np.concatenate(pieces))
    step = _step(g, (raw.shape[1] - 3) // 2, substeps, tangent)
    process = step.mapaccum(len(raw))
    zero = np.zeros(step.size1_in(0))
    data = raw.T.copy(order="F")

    def predict(vector):
        out = np.asarray(process(zero, data, vector))
        if not np.all(np.isfinite(out)) or np.max(np.abs(out)) > 1e50:
            raise ArithmeticError("Divergent flow or sensitivity")
        return out[0], out[3::3].T

    return predict


def limits(g: ports.Graph):
    bounds = []
    for name in g.parameters():
        if name == "slope":
            pair = (-4.0, 4.0)
        elif name == "shift":
            pair = (-1.0, 1.0)
        elif name in g.nonlinear():
            pair = (MIN_RATE, MAX_RATE)
        elif name in {"outflow", "coupling", "exchange_scale"}:
            pair = (1.0e-5, 5 * MAX_RATE)
        else:
            pair = (-np.inf, np.inf)
        bounds.append(pair)
    return np.array(bounds).T


def optimize(
    seed: dict, d: dict, rows: list[dict], *, substeps: int = 2, calls: int = 70
) -> dict:
    """Optimize parameters of the entire self-driven model, with exact tangents."""
    events = [inputs(r) for r in rows]
    ys = [ports.series(d, d["target"], r["targets"][d["target"]])[1:] for r in rows]
    target = np.concatenate(ys)
    weight = np.concatenate(
        [np.full(len(y), math.sqrt(len(target) / len(y) / len(ys))) for y in ys]
    )
    g = ports.Graph.restore(seed["graph"])
    lower, upper = limits(g)
    simulate = operator(g, d, events, substeps, True)
    keys = g.parameters()
    start = np.clip([seed["p"][n] for n in keys], lower, upper)
    count = {"simulations": 0, "divergences": 0}
    last: dict[str, Any] = {}

    def residual(x):
        if last and np.array_equal(x, last["p"]):
            return last["r"]
        count["simulations"] += 1
        try:
            y, j = simulate(x)
            r, jac = (y - target) * weight, j * weight[:, None]
        except ArithmeticError:
            count["divergences"] += 1
            if count["simulations"] == 1:
                raise
            r, jac = np.full_like(target, 1e60), np.zeros((len(target), len(keys)))
        last.update(p=x.copy(), r=r, jac=jac)
        return r

    def sensitivity(x):
        residual(x)
        return last["jac"]

    result = least_squares(
        residual,
        start,
        jac=sensitivity,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=calls,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    return {
        "graph": seed["graph"],
        "p": dict(zip(keys, result.x.tolist(), strict=True)),
        "converged": bool(result.success),
        "termination": int(result.status),
        "objective": float(2 * result.cost / len(target)),
        "substeps": substeps,
        **count,
    }


def precision(fit: dict, d: dict, events: list[dict], *, factor: int = 1):
    """One unbroken rollout per design. Starts remain in measurement units."""
    g = ports.Graph.restore(fit["graph"])
    x = [fit["p"][n] for n in g.parameters()]
    curves, _ = operator(g, d, events, fit["substeps"] * factor, False)(x)
    y = d["target"]
    shift, scale = d["levels"][y]
    out = []
    index = 0
    for event in events:
        count = len(event["time"]) - 1
        pred = shift + scale * curves[index : index + count]
        out.append({y: [event["initial"][y], *pred.tolist()]})
        index += count
    return out
