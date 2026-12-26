"""Readable equations and machine-replayable graph records from the same fit."""

from __future__ import annotations

import re
from collections import defaultdict
from math import fsum, isclose, isfinite, prod

import numpy as np

from . import graph, integrate
from .public import Brief


def n(x: float) -> str:
    return f"{x:.7g}"


def _term(flow: graph.Flow, width: float | None):
    if not flow.factors:
        return ""
    a, *tail = flow.factors
    if width is None:
        op = a
    else:
        w = n(width)
        op = {
            "sat": f"{a}/({w} + |{a}|)",
            "hill": f"{a}²/({w}² + {a}²)",
            "inhibit": f"{w}²/({w}² + {a}²)",
            "tanh": f"tanh({a}/{w})",
            "sin": f"sin({a}/{w})",
            "log": f"asinh({a}/{w})",
        }[flow.shape]
    return " · " + " · ".join((op, *tail))


def polynomial(model: graph.Model, p: np.ndarray, scales: dict, duration: float):
    """Combine like monomials and express measured quantities in original units.

    For each hidden coordinate with one unambiguous positive bilinear gain
    in a measured rate, choose units that give that gain value 1. Otherwise
    balance a unique opposite interaction, or retain the fitted units.
    This is a coordinate change for presentation only.
    """
    if any(f.shape != "level" for f in model.flows):
        return None
    contributions = defaultdict(list)
    for flow, value in zip(model.flows, p[: len(model.flows)], strict=True):
        for effect in flow.effects:
            key = (effect[1:], tuple(sorted(flow.factors)))
            contributions[key].append(value if effect.startswith("+") else -value)
    coefficients = {k: fsum(v) for k, v in contributions.items()}
    units = dict(scales)
    for z in model.z:
        gains, balances = set(), set()
        for (y, factors), value in coefficients.items():
            if y not in scales or y not in factors or z not in factors:
                continue
            if len(factors) == 2 and value > 0:
                gains.add(value / duration)
            other = coefficients.get((z, factors), 0)
            if value * other < 0:
                balances.add(-scales[y] * value / other)
        choice = gains or balances
        units[z] = next(iter(choice)) if len(choice) == 1 else 1.0
    rates = defaultdict(dict)
    for (dest, factors), value in coefficients.items():
        conversion = duration * prod(units[k] for k in factors) / units[dest]
        gain = value / conversion
        if not isfinite(gain) or not isclose(gain * conversion, value, rel_tol=1e-12):
            raise ValueError("Lost precision in displayed coordinates")
        rates[dest][factors] = gain
    return units, dict(rates)


def _converted(brief: Brief, field: integrate.Field, p: np.ndarray, settings: dict):
    scales = {k: settings["scale"][v] for k, v in brief.keys.items()}
    result = polynomial(field.model, p, scales, settings["duration"])
    if result is None:
        return None
    units, rates = result
    labels = [f"{k.upper()} = {name}" for k, name in brief.keys.items()]
    starts, equations = [], []
    for i, key in enumerate(field.states):
        if key in field.model.z:
            labels.append(f"{key.upper()} = {n(units[key])} · {key}")
            initial = units[key] * field.starts(p)[i]
            starts.append(f"{key.upper()}(0) = {n(initial)}")
        terms = []
        for factors, gain in rates[key].items():
            sign = " - " if gain < 0 else (" + " if terms else "")
            terms.append(
                sign + " · ".join([n(abs(gain)), *(v.upper() for v in factors)])
            )
        equations.append(f"d{key.upper()}/dt = {''.join(terms).strip()}")
    return "\n".join([*labels, "", *equations, "", *starts])


def render(brief: Brief, record: dict, scales: dict, semantics: dict | None = None):
    """Human-readable dimensionless rates. Keep raw precision in the record."""
    model = graph.restore(brief, record["option"]["model"])
    field = integrate.Field.build(brief, model)
    theta = np.array(record["result"]["theta"])
    rates = {name: [] for name in field.states}
    joint = []
    for i, f in enumerate(model.flows):
        w = theta[field.widths[i]] if i in field.widths else None
        line = n(abs(theta[i])) + _term(f, w)
        if len(f.effects) > 1:
            v = f"v{len(joint) + 1}"
            joint.append(f"{v} = {line}")
            line = v
        for sign in f.effects:
            terms = rates[sign[1:]]
            negative = (theta[i] < 0) != (sign[0] == "-")
            terms.append((" - " if negative else (" + " if terms else "")) + line)
    rates = [f"d{key}/ds = {''.join(v).strip()}" for key, v in rates.items()]
    definitions = [
        f"{key} = {v} / {n(scales['scale'][v])}" for key, v in brief.keys.items()
    ]
    starts = field.starts(theta)[len(brief.y) :]
    starts = [f"{key}(0) = {n(x)}" for key, x in zip(model.z, starts, strict=True)]
    roles = list(model.hidden)
    if semantics:
        roles = [z["role"] + " · " + z["initial"] for z in semantics["hidden"]]
    return {
        "converted": _converted(brief, field, theta, scales),
        "axes": [f"s = elapsed time / {n(scales['duration'])}", *definitions],
        "equations": [*joint, *rates],
        "starts": ["Each y starts at its scaled measurement.", *starts],
        "roles": [f"{k} — {v}" for k, v in zip(model.z, roles, strict=True)],
        "hypothesis": semantics["hypothesis"] if semantics else None,
    }


def parent(brief: Brief, envelope: dict):
    """Display a sealed historical equation by substitution, never evaluation."""
    r = envelope["record"]
    if envelope["kind"] != "equation":
        return None
    if not {"symbols", "variables"}.issubset(r["equations"]):
        raise ValueError("Unrecognized parent equation format")
    eq = r["equations"]
    aliases = {v: k for k, v in brief.keys.items()}
    names = {k: aliases[v] for k, v in envelope["names"].items() if v in aliases}
    hidden = [key for key in eq["variables"] if key not in names]
    names.update({k: f"z{i + 1}" for i, k in enumerate(hidden)})
    params = {k: f"({n(v)})" for k, v in r["parameters"].items()}
    table = params | names | {k: names[v] for k, v in eq["symbols"].items()}

    def pretty(text):
        return re.sub(r"\b[A-Za-z_]\w*\b", lambda m: table.get(m[0], m[0]), text)

    return {
        "axes": ["t in original units", *[f"{k} = {v}" for k, v in brief.keys.items()]],
        "equations": [
            f"d{names[k]}/dt = {pretty(v['expression'])}"
            for k, v in eq["variables"].items()
        ],
        "starts": [
            "Each y starts at its measurement.",
            *[
                f"{names[k]}(0) = {pretty(r['initials'][k]['expression'])}"
                for k in hidden
            ],
        ],
        "roles": [],
        "hypothesis": None,
    }
