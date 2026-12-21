"""Attach probes to other registered numerical representations.

These adapters call the fitted model kernels with their own coordinate
systems. No printed equation is evaluated. The decision rule has no access
to model format, task name, prompt, driver names or record identifiers.
"""

from __future__ import annotations

import numpy as np

from scripts.automatic_graphs import ports, rollout
from scripts.closed_response import dynamics
from scripts.forecast_all import issue
from scripts.graph_family import edits, feedback, predict
from scripts.graph_gains.flow import InputGraph
from scripts.orion_unified import special
from scripts.phase_c_run import realize

from . import typed
from .flow import Law, Port, Schedule


def _symbols(n, m, size):
    import casadi as ca

    return ca.SX.sym("state", n), ca.SX.sym("u", m), ca.SX.sym("coeff", size)


def _build(record, states, inputs, equations, x, u, p, f, y, point, designs, fixed=()):
    """Respect the named structural dependencies and excluded transport rates."""
    import casadi as ca

    sites = []
    eta = ca.SX.sym("eta", len(equations))
    rates = list(f)
    names = states + inputs
    for j, i in enumerate(equations):
        name = states[i]
        drivers = tuple(sorted(record["dependencies"][name]))
        if not set(drivers) <= set(names):
            raise ValueError("Missing direct driver")
        mode = "rate" if name in record["layout"]["initial"] else "speed"
        sites.append(Port(name, drivers, (name,), mode))
        # A change of speed leaves a zero rate unchanged at a boundary.
        rates[i] += eta[j] if mode == "rate" else f[i] * eta[j]
    core = ca.Function(
        "rates", [x, u, p, eta], [ca.vertcat(*rates), y, ca.vertcat(x, u)]
    )
    return Law(
        core,
        names,
        record["layout"]["initial"],
        sites,
        np.asarray(point),
        [i for i in range(len(point)) if i not in fixed],
        designs,
    )


def balance(record: dict, requests: list[dict]) -> Law:
    """Differentiate the registered one-step map in step length at zero to recover f."""
    import casadi as ca

    model = record["model"]
    search = model["search"]
    trial = search["roster"][model["models"]["selected"]]
    design = search["design"]
    graph = ports.Graph.restore(trial["graph"])
    keys = graph.parameters()
    names = [*design["drivers"], *design["aux"]]
    target = design["target"]
    states = [target, "@source", "@exchange"]
    point = [trial["p"][k] for k in keys]
    x, u, p = _symbols(3, len(names), len(keys))
    h = ca.SX.sym("dt")
    nxt = rollout._step(graph, len(names), 1, False)(x, ca.vertcat(h, 0, 0, u, u), p)
    rates = ca.vertsplit(ca.substitute(ca.jacobian(nxt, h), h, 0))
    designs = []
    for q in requests:
        dt, signals, y0 = ports.arrays(design, q)
        start = np.array(
            [
                y0,
                trial["p"].get("source_start", 0.0),
                trial["p"].get("exchange_start", 0.0),
            ]
        )
        designs.append(Schedule(start, signals, dt))
    shift, scale = design["levels"][target]
    enabled = [i for i, k in enumerate(states) if k in record["dependencies"]]
    fixed = [i for i, k in enumerate(keys) if k in ("source_start", "exchange_start")]
    return _build(
        record,
        states,
        names,
        enabled,
        x,
        u,
        p,
        rates,
        shift + scale * x[0],
        point,
        designs,
        fixed,
    )


def loop(record: dict, requests: list[dict]) -> Law:
    """Keep the signed state orientation, time scale and shared initial preparation."""
    import casadi as ca

    m = record["model"]
    base, edge = m["baseline"], m["feedback"]
    terms, point = predict.unpack(base)
    if edge is not None:
        point = np.r_[point, edge["gain"]]
    x, u, p = _symbols(4, 1, len(point))
    args = (ca.vertsplit(x), u[0], ca.vertsplit(p), terms)
    rates = (
        edits.field(*args, ca)
        if edge is None
        else feedback.field(*args, edge["state"], ca)
    )
    a, b = base["orientation"]
    scale = base["scales"]
    name, driver = base["target"], base["input"]
    designs = []
    for q in requests:
        raw = feedback.data.event(q, driver, name, training=False)
        item = feedback.data.normalize(scale, raw)
        designs.append(
            Schedule(
                np.array([0.0, point[10], point[11], b * item.y[0]]),
                a * item.u[:, None],
                np.diff(item.t),
            )
        )
    y = scale["output_origin"] + scale["output"] * b * x[-1]
    return _build(
        record,
        ["@m", "@x", "@v", name],
        [driver],
        range(4),
        x,
        u,
        p,
        rates,
        y,
        point,
        designs,
        [10, 11],
    )


def gain(record: dict, requests: list[dict]) -> Law:
    """The paired transport rates stay tied. Their carriers cannot be edited alone."""
    import casadi as ca

    m = record["model"]
    trial = m["trial"]
    graph = InputGraph(m["model"], trial["driver"], trial["lag"])
    g = graph.g
    point = trial["point"]
    graph.validate(point)
    parameters = [*graph.unpack(point)]
    if graph.lag:
        parameters.extend(point[len(graph.columns) :])
    x, u, p = _symbols(graph.n, 2 + len(g["ports"]), len(parameters))
    values = ca.vertsplit(p)
    if graph.lag:
        rates = dynamics._rates(
            graph.extra,
            ca.vertsplit(x[:-1]),
            [*ca.vertsplit(u), x[-1]],
            values[:-1],
            ca.sqrt,
            ca.tanh,
        )
        rates.append(ca.exp(p[-1]) * (u[2 + graph.index] - x[-1]))
    else:
        rates = graph.rhs(ca.vertsplit(x), ca.vertsplit(u), values, ca)
    states = [*graph.labels, "@return", *special._transit(g)]
    allowed = [*graph.output, *graph.hidden]
    if graph.lag:
        states.append("@input_lag")
        allowed.append(graph.n - 1)
    labels = [
        g["driver"]["driver"],
        (g.get("loss") or {"name": "@inactive"})["name"],
        *[d["name"] for d in g["external"]],
    ]
    designs = []
    for q in requests:
        t, y0, signals = graph.bindings(q)
        start = np.asarray(graph.start(y0, parameters))
        designs.append(Schedule(start, signals, np.diff(t)))
    values = {
        k: graph.center[i] + graph.scale[i] * x[i] for i, k in enumerate(graph.labels)
    }
    y = ca.vertcat(*(values[k] for k in record["layout"]["initial"]))
    return _build(
        record, states, labels, allowed, x, u, p, rates, y, parameters, designs
    )


def load(record: dict, requests: list[dict]) -> Law:
    """Dispatch only on the trusted numerical representation of a verified record."""
    for q in requests:
        issue.validate(record["layout"], q)
    if "variables" in record["equations"]:
        return typed.load(record, requests)
    fn = {"balance": balance, realize.LOOP: loop, realize.GAIN: gain}.get(
        record["method"]
    )
    if fn is None:
        raise ValueError("Unsupported numerical representation")
    return fn(record, requests)
