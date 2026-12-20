"""DOP853 replay of stored equations from the same observable starts.

Reuse fitted coefficients, scaling rules and input semantics. Do not call
any of the step routines, shooting code or comparison criteria. Preserve all
corners of the piecewise-linear inputs. This audits integrations, not the
biological truth of a family or its uniqueness.
"""

from __future__ import annotations

from itertools import pairwise
from math import exp, tanh

import numpy as np
from scipy.integrate import solve_ivp

from scripts.automatic_graphs import ports
from scripts.closed_response import dynamics as dyn
from scripts.orion_cycles import model as lag
from scripts.orion_cycles import oscillator as inhibited
from scripts.orion_stability import model as stable
from scripts.orion_stability import oscillator as excited
from scripts.shape_response import affine, cascade, waves


def piecewise(t, u, x0, rhs):
    """Solve in double precision with every command corner as a hard endpoint."""
    t = np.asarray(t, dtype=float)
    u = np.asarray(u, dtype=float).reshape(len(t), -1)
    if len(t) < 2 or not np.all(np.diff(t) > 0) or not np.isfinite(u).all():
        raise ValueError("Unordered times or nonfinite signal")
    slope = np.diff(u, axis=0) / np.diff(t)[:, None]
    gap = np.max(abs(np.diff(slope, axis=0)), axis=1, initial=0.0)
    # Do not silently smooth small but nonzero input corners.
    edges = [0, *(np.where(gap > 0)[0] + 1), len(t) - 1]
    y = np.empty((len(t), len(x0)))
    y[0] = x0
    for i, j in pairwise(edges):

        def step(q, state, *, start=i):
            return rhs(state, u[start] + (q - t[start]) * slope[start])

        result = solve_ivp(
            step,
            (t[i], t[j]),
            y[i],
            method="DOP853",
            t_eval=t[i + 1 : j + 1],
            rtol=2.0e-10,
            atol=2.0e-12,
            max_step=(t[j] - t[i]) / 4.0,
        )
        if not result.success or not np.isfinite(result.y).all():
            raise ArithmeticError(result.message)
        y[i + 1 : j + 1] = result.y.T
    return y


def balance(graph, event):
    result = graph["search"]
    d = result["design"]
    row = result["roster"][graph["models"]["selected"]]
    g = ports.Graph.restore(row["graph"])
    p = row["p"]
    h, u, y0 = ports.arrays(d, event)
    t = np.r_[0.0, np.cumsum(h)]
    start = [y0, p.get("source_start", 0.0), p.get("exchange_start", 0.0)]

    def rhs(state, v):
        y, r, q = state
        shift = p.get("shift", 0.0)
        mult = exp(4.0 * (tanh(0.25 * p.get("slope", 0.0) * y + shift) - tanh(shift)))
        if g.x is not None:
            r = p.get("source_offset", 0.0) + p["source_scale"] * v[g.x]
            dr = 0.0
        else:
            production = sum(p[f"source{i}"] * v[i] for i in g.production)
            dr = (
                p.get("renewal", 0.0)
                + production
                - (p["source_rate"] + p.get("feedback_rate", 0.0) * mult) * r
            )
        if g.q is not None:
            ex = p["exchange_scale"] * v[g.q]
            dq = 0.0
        else:
            ex = q - p["coupling"] * y
            target = sum(p[f"exchange{i}"] * v[i] for i in g.exchange)
            dq = p["exchange_rate"] * (target - ex)
        direct = sum(p[f"drive{i}"] * v[i] for i in g.supply)
        return [p["bias"] + direct - p["outflow"] * y + ex + mult * r, dr, dq]

    y = piecewise(t, u, start, rhs)[:, 0]
    name = d["target"]
    zero, scale = d["levels"][name]
    return {name: zero + scale * y}


def pulse(model, e):
    g = model["graph"]
    p = dyn.vector(g, model["coefficients"])
    t, y0, v = dyn.signals(g, e)
    x0 = np.zeros(dyn.dimensions(g))
    x0[:2] = y0
    series = piecewise(t, v, x0, lambda x, w: dyn.rhs(g, x, w, p))
    return {
        k: g["center"][i] + g["units"][i] * series[:, i]
        for i, k in enumerate(g["targets"])
    }


def split(edit, e):
    if edit["solution"]["kind"] != "coupled":
        raise ValueError("Independent solver requires coupled response equations")
    d, model = edit["driver"], edit["solution"]["fit"]
    m = edit["affine"]
    g = model["graph"]
    p = cascade.vector(g, model["coefficients"])
    t = (np.asarray(e["time"]) - e["time"][0]) / d["duration"]
    all_signals = (
        e["inputs"]
        | e["auxiliaries"]
        | {k: np.full(len(t), val) for k, val in e["covariates"].items()}
    )
    all_signals[d["driver"]] = np.full(len(t), d["zero"])
    u = np.column_stack(
        [waves.stimuli(d, [e])[0], *(all_signals[k] for k in m["signals"])]
    )
    a, b, c = (np.asarray(m[k]) * d["duration"] for k in ["A", "B", "c"])
    n = len(a)
    x0 = np.r_[affine.initialize(m, e), np.zeros(cascade.count(g))]

    def rhs(state, w):
        return np.r_[a @ state[:n] + b @ w[1:] + c, cascade.rhs(g, state[n:], w[0], p)]

    series = piecewise(t, u, x0, rhs)
    return {
        k: series[:, m["states"].index(k)] + g["units"][j] * series[:, n + j]
        for j, k in enumerate(g["names"][:2])
    }


def loop(m, e, *, inhibitor):
    mdl, field = (lag, inhibited.field) if inhibitor else (stable, excited.field)
    point = [m["parameters"][k] for k in mdl.NAMES]
    s = m["scales"]
    a, b = m["orientation"]
    target = m["target"]
    req = mdl.normalize(s, mdl.event(e, m["input"], target, training=False))
    x0 = [0.0, point[10], point[11], b * req.y[0]]
    y = piecewise(req.t, a * req.u, x0, lambda x, w: field(x, float(w[0]), point))[
        :, -1
    ]
    return {target: s["output_origin"] + b * s["output"] * y}


def difference(forecast, reference, scales):
    if not forecast.keys() == reference.keys() == scales.keys():
        raise ValueError("Incomplete replay")
    discrepancies = {}
    for k, y in reference.items():
        issued = np.asarray(forecast[k])
        if (
            issued.shape != np.shape(y)
            or not np.isfinite(issued).all()
            or not np.isfinite(y).all()
            or not scales[k] > 0
        ):
            raise ValueError("Different grid, nonfinite prediction or missing scale")
        discrepancies[k] = float(np.max(np.abs(issued - y)) / scales[k])
    return discrepancies
