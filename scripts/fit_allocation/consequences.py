"""Check predictions on the realized input-to-output contribution after refitting.

A hidden integrator and its observed contribution can behave very differently.
The optional long-run claims below require explicit structure. No extractor
interprets untrusted narrative text and nothing here changes a forecast.
"""

from __future__ import annotations

import numpy as np

from scripts.transfer_hybrid import fit
from scripts.transfer_hybrid import modes as m
from scripts.transfer_hybrid import operators as op

DEGREE = {"X": 1, "X^2": 2, "X^3": 3}


def sustained(term: m.Term, gain: float) -> dict:
    """Limit of a single fitted contribution under a maintained unit driver."""
    unknown = {"bounded": None, "limit": None, "power": None}
    if gain == 0:
        return {"bounded": True, "limit": 0.0, "power": 0}
    # In a post-map the real argument spans an interval. Unknown domain,
    # discontinuity or growth cannot be resolved by a finite numeric grid.
    if term.after and not m.ordinary(term):
        return unknown
    try:
        amp = float(op.transform(term.op, np.ones(1), term.scale)[0])
    except (ValueError, ArithmeticError):
        return unknown
    if term.mode != "integral":
        # All permitted nonintegrating state matrices are Hurwitz. The
        # adaptive and velocity modes have zero DC gain. Maps subtract f(0).
        end = 0.0 if term.mode in ("adapt", "velocity") else gain * amp
        return {"bounded": True, "limit": end, "power": 0}
    if not term.after:
        if amp == 0.0:
            return {"bounded": True, "limit": 0.0, "power": 0}
        return {"bounded": False, "power": 1, "limit": None}
    if term.op in DEGREE:
        return {"bounded": False, "power": DEGREE[term.op], "limit": None}
    if term.op == "tanh(A*X)":
        return {"bounded": True, "limit": gain, "power": 0}
    if term.op == "X/(1+A*abs(X))":
        return {"bounded": True, "limit": gain / term.scale, "power": 0}
    if term.op == "sin(A*X)":
        return {"bounded": True, "limit": None, "power": 0}
    return unknown


def pulse(terms, weights, n: int) -> dict:
    """Re-elicit the input sign and scaling of the sum on one nominated route."""
    if not terms or n < 2:
        raise ValueError("Empty route or duration")
    command = np.ones((2, n))
    command[1] *= 2
    missing = {"sign": None, "doubling": None}
    try:
        paths = sum(
            (g * m.column(command, t) for t, g in zip(terms, weights, strict=True)),
            start=np.zeros_like(command),
        )
    except (ValueError, ArithmeticError):
        return missing
    if not np.all(np.isfinite(paths)):
        return missing
    index = np.argmax(np.abs(paths), axis=1)
    p = paths[np.arange(2), index]
    if abs(p[0]) < 1e-12:
        return missing
    ratio = float(abs(p[1] / p[0]))
    ambiguous = bool(np.any(np.isclose(paths[0], -p[0], rtol=1e-10, atol=1e-14)))
    sign = "positive" if p[0] > 0 else "negative"
    return {
        "sign": None if ambiguous else sign,
        "doubling": "less" if ratio < 1.8 else "more" if ratio > 2.2 else "twice",
        "ratio": ratio,
        "peaks": p.tolist(),
        "ticks": index.tolist(),
    }


def verdict(expected: dict, actual: dict) -> str:
    """Missing measurements and open claims never count as successes."""
    keys = [k for k in ("sign", "doubling") if expected[k] != "open"]
    if any(actual[k] is not None and expected[k] != actual[k] for k in keys):
        return "contradicted"
    if not keys or any(actual[k] is None for k in keys):
        return "unresolved"
    return "consistent"


def stress(tail: dict, step: dict) -> dict:
    """Optional mathematical predictions for an isolated, unit-step response."""
    growth = tail["power"]
    finite = tail["bounded"]
    vanishes = (
        tail["limit"] == 0 if (tail["limit"] is not None or finite is False) else None
    )
    return {
        "bounded": finite,
        "temporary": None if not step.get("peaks") else vanishes,
        "linear_ramp": None if growth is None else growth == 1,
    }


def audit(record: dict, states: list[dict], n: int) -> dict:
    """Separate routed, sponsored and additional-map contributions."""
    selected = fit.as_hypothesis(record["pick"], record["refit"])
    terms = selected.terms
    gains = selected.gains[1:]
    items = []
    for t, g in zip(terms, gains, strict=True):
        step = pulse([t], [g], n)
        tail = sustained(t, g)
        items.append({"step": step, "tail": tail, "tests": stress(tail, step)})
    claims = []
    for k, state in enumerate(states, 1):
        idx = [
            i for i, t in enumerate(terms) if t.role == (state["driver"], state["mode"])
        ]
        if not idx:
            claims.append({"id": k, "status": "absent"})
            continue
        joint = pulse([terms[i] for i in idx], [gains[i] for i in idx], n)
        parts = [verdict(state, items[i]["step"]) for i in idx]
        status = verdict(state, joint)
        # A role identifies neither which term nor a unique interpretation
        # when several components coexist. Be conservative about assignment.
        if any(z != status for z in parts):
            status = "mixed"
        claims.append(
            {
                "id": k,
                "indices": idx,
                "joint": joint,
                "status": status,
                "sponsored": [i for i in idx if selected.origins[i] == k],
                "terms": parts,
            }
        )
    return {"terms": items, "claims": claims}
