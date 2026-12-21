"""Adapt the existing typed expression and initialization language.

Coefficients shared with initial maps stay fixed. A declared joint balance
uses one perturbation of an existing coefficient everywhere it occurs.
"""

from __future__ import annotations

from graphlib import TopologicalSorter

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.research import trajectory_function_fitting as solver
from scripts.orion_unified import integrated

from .flow import Law, Port, Schedule


def _schedule(model, point: np.ndarray, event: dict) -> Schedule:
    t = np.array(event["time"])
    series = event["inputs"] | event["auxiliaries"] | {"t": t}
    series.update({k: np.full(len(t), v) for k, v in event["covariates"].items()})
    first = event["initial"] | {k: y[0] for k, y in series.items()}
    values = model.initialize(point, [first[k] for k in model.readings])
    u = np.asarray([series[k] for k in model.forcings]).reshape(
        len(model.forcings), len(t)
    )
    return Schedule(np.asarray(values).ravel(), u.T, np.diff(t))


def compiler(
    spec: dict, params: dict, names: list[str], aliases: dict, requests: list[dict]
) -> Law:
    """Use typed formulas directly and preserve topological order at every RK stage."""
    import casadi as ca

    g, f = spec["graph"], spec["formula"]
    model = solver._Rollout(g, f, names, 1)
    parser = RestrictedParser()
    if set(params) != set(model.parameters) or set(aliases) != set(g["variable_types"]):
        raise ValueError("Inconsistent fitted formula")
    point = np.array([params[k] for k in model.parameters])
    states = model.states
    signals = model.forcings
    algebraic = set(g["variable_types"]) - set(states)
    order = list(
        TopologicalSorter(
            {n: sorted(set(g["sources"][n]) & algebraic) for n in sorted(algebraic)}
        ).static_order()
    )
    all_names = [*states, *order]
    driver = solver._effective_sources(g, f, params)
    parsed = {k: parser.parse(text, location=k) for k, text in f["equations"].items()}
    tied = set()
    for text in f["initializers"].values():
        tied.update(parser.parse(text, location="initial").symbols)
    free = [i for i, k in enumerate(model.parameters) if k not in tied]
    x, u, p = [
        ca.SX.sym(k, n)
        for k, n in (
            ("state", len(states)),
            ("signal", len(signals)),
            ("param", len(point)),
        )
    ]
    env = dict(zip(states, ca.vertsplit(x), strict=True)) | dict(
        zip(signals, ca.vertsplit(u), strict=True)
    )
    q = dict(zip(model.parameters, ca.vertsplit(p), strict=True))
    protected = any(
        spec.get("evidence", {}).get(k)
        for k in ("transfer", "external_outlet", "balance", "removal")
    )
    sites = {}
    if protected:
        for i in free:
            k = model.parameters[i]
            affected = [n for n in all_names if k in parsed[n].symbols]
            if not affected or not point[i]:
                continue
            # Only allow coordinates already present in every affected equation.
            shared = set.intersection(*(set(driver[n]) for n in affected))
            if shared:
                sites[k] = Port(
                    k,
                    tuple(sorted(aliases.get(v, v) for v in shared)),
                    tuple(aliases[n] for n in affected),
                    "coefficient",
                )
    else:
        for n in all_names:
            kind = "algebraic" if n in algebraic else "rate"
            sites[n] = Port(
                aliases[n],
                tuple(sorted(aliases.get(v, v) for v in driver[n])),
                (aliases[n],),
                kind,
            )
    delta = ca.SX.sym("change", len(sites))
    changes = dict(zip(sites, ca.vertsplit(delta), strict=True))
    if protected:
        for k, e in changes.items():
            q[k] *= 1 + e
        changes = {}
    for k in order:
        env[k] = _translate(ca, parsed[k], env | q) + changes.get(k, 0.0)
    rhs = ca.vertcat(
        *(_translate(ca, parsed[k], env | q) + changes.get(k, 0.0) for k in states)
    )
    targets = ca.vertcat(*(env[n] for n in names))
    levels = [*all_names, *signals]
    compiled = ca.Function(
        "typed", [x, u, p, delta], [rhs, targets, ca.vertcat(*(env[k] for k in levels))]
    )
    return Law(
        compiled,
        [aliases.get(k, k) for k in levels],
        names,
        list(sites.values()),
        point,
        free,
        [_schedule(model, point, e) for e in requests],
    )


def load(record: dict, requests: list[dict]) -> Law:
    raw = integrated.extract(record["method"], record["model"])
    return compiler(
        raw["spec"],
        record["parameters"],
        record["layout"]["initial"],
        record["equations"]["symbols"],
        requests,
    )
