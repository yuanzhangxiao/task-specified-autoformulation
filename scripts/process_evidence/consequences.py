"""Conditional implications of two common mathematical structures in a fitted model.

These are post-selection diagnostics. They do not certify a hidden state's identity.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from scripts.feedback_paths import graph, integrate

from .coordinates import Link


def equilibrium(b, spec: Link, theta, settings, start_values):
    """Bracket a held-input attracting equilibrium using exact fitted numbers.

    Valid whenever the initial state at the plateau lies in the stated domain.
    This gives a limit, not a finite-time tolerance or return to an arbitrary start.
    """
    spec.validate(b)
    p = {k: Fraction(float(v)) for k, v in spec.check(theta).items()}
    # Avoid introducing the floating-point zero used in the numerical solver.
    p.setdefault("third", Fraction())
    name = b.keys[spec.target]
    unit = Fraction(float(settings["scale"][name]))
    restricted = b.task.domains[name] != "unspecified"
    if unit <= 0 or not start_values or not np.isfinite(start_values).all():
        raise ValueError("Need positive units and finite measured starts")
    high = None
    if spec.link == "odds":
        high = Fraction(spec.maximum) + p["margin"]
    if p["response"] == 0:
        return {"status": "inactive"}
    if restricted and p["rate"] <= 0:
        return {"status": "no_positive_root"}

    def rate(y):
        return spec.rate(y, p)

    if high is not None and rate(high) >= 0:
        return {"status": "no_interior_root"}
    if spec.feedback == "quadratic" and not restricted:
        return {"status": "unsigned_derivative"}
    if any(
        (restricted and v < 0)
        or (spec.link != "linear" and v <= 0)
        or (high is not None and Fraction(float(v)) >= unit * high)
        for v in start_values
    ):
        return {"status": "invalid_start"}
    left = Fraction(0 if restricted else -1)
    right = Fraction(1) if high is None else high
    while rate(left) < 0:
        left *= 2
    while rate(right) > 0:
        right *= 2
    for _ in range(100):
        mid = (left + right) / 2
        if rate(mid) > 0:
            left = mid
        else:
            right = mid
    if rate(left) < 0 or rate(right) > 0:
        raise ArithmeticError("Invalid sign certificate")
    root = float((left + right) * unit / 2)
    return {
        "status": "attracting",
        "normalized": float((left + right) / 2),
        "level": root,
        "bracket": [str(left * unit), str(right * unit)],
        "ceiling": None if high is None else float(high * unit),
        "start_range": [min(start_values), max(start_values)],
        "max_initial_gap": max(abs(root - v) for v in start_values),
        "equal_to_every_start": all(
            rate(Fraction(float(v)) / unit) == 0 for v in start_values
        ),
        "response_sign": 1 if p["response"] > 0 else -1,
    }


def pure_return(b, record, settings):
    """Recognize a single-source integral and a signed odd feedback in raw units."""
    if "model" not in record["option"] or len(b.y) != 1:
        return None
    m = graph.restore(b, record["option"]["model"])
    if len(m.z) != 1 or len(m.flows) != 4:
        return None
    y, z = b.y[0], m.z[0]
    f = integrate.Field.build(b, m)
    p = np.array(record["result"]["theta"])
    if len(p) != f.count or not np.isfinite(p).all():
        raise ValueError("Invalid fitted coefficients")
    terms = {}
    for i, flux in enumerate(m.flows):
        if len(flux.effects) != 1 or len(flux.factors) != 1:
            return None
        dst = flux.effects[0]
        src = flux.factors[0]
        key = (src, dst[1:])
        if key in terms:
            return None
        if key != (z, y) and flux.shape != "level":
            return None
        weight = float(p[i]) * (1 if dst[0] == "+" else -1)
        terms[key] = (
            weight,
            flux.shape,
            float(p[f.widths[i]]) if i in f.widths else 1.0,
        )
    drivers = [s for s in b.u if (s, y) in terms]
    if len(drivers) != 1 or not {(z, y), (y, z), (y, y)} <= terms.keys():
        return None
    u = drivers[0]
    a = terms[y, z][0]
    d, shape, w = terms[z, y]
    if a * d >= 0 or w <= 0 or shape not in {"level", "sat", "sin", "tanh", "log"}:
        return None
    orientation = 1 if a > 0 else -1

    def scale(key):
        return settings["scale"][b.keys[key]]

    dt = settings["duration"]
    return {
        "source": b.keys[u],
        "target": b.keys[y],
        "shape": shape,
        "hidden_multiplier": orientation / w,
        "hidden_start": float(orientation * f.starts(p)[1] / w),
        "integral_rate": abs(a) / (dt * w * scale(y)),
        "self": terms[y, y][0] / dt,
        "driver": terms[u, y][0] * scale(y) / (dt * scale(u)),
        "feedback": orientation * d * scale(y) / dt,
    }


def inspect(b, settings, row, events):
    if "readout" in row["option"]:
        law = Link.restore(b, row["option"]["readout"])
        starts = [e["targets"][b.keys[law.target]][0] for e in events]
        return {
            "held_limit": equilibrium(b, law, row["result"]["theta"], settings, starts)
        }
    return {"pure": pure_return(b, row, settings)}
