"""Sufficient continuous-time sign check of the *stored* polynomial field.

Public targets have positive scale and no shift. Hidden coordinates here are
their actual levels rather than the solver's offsets from preparation.
"""

from __future__ import annotations

from fractions import Fraction
from math import isfinite

from scripts.feedback_paths.graph import Model
from scripts.robust_transfer import models

ONE = "1"


def states(t, graph: Model) -> tuple[str, ...]:
    """Nonnegative obligations on measured levels and on latent stocks."""
    b = t.brief
    return tuple(y for y in b.y if b.task.domains[b.keys[y]] == "nonnegative") + tuple(
        z for z, k in zip(graph.z, graph.hidden, strict=True) if k == "stock"
    )


def sources(g: Model, target: str):
    """Yield every signed degree-two-or-less term remaining at target zero."""
    for j, flow in enumerate(g.flows):
        if flow.shape != "level":
            raise ValueError("Non-polynomial rate")
        for effect in flow.effects:
            if effect[1:] == target and target not in flow.factors:
                if len(flow.factors) > 2:
                    raise ValueError("High degree boundary")
                args = (*flow.factors, *((ONE,) * (2 - len(flow.factors))))
                yield j, (1 if effect[0] == "+" else -1), tuple(sorted(args))


def pivots(matrix):
    """Exact symmetric Schur complements. A zero diagonal requires a zero row."""
    result = []
    while matrix:
        v = matrix[0][0]
        result.append(str(v))
        if v < 0 or (v == 0 and any(matrix[0])):
            return False, result
        tail = matrix[1:]
        matrix = [
            [
                x - (row[0] * b / v if v else 0)
                for x, b in zip(row[1:], matrix[0][1:], strict=True)
            ]
            for row in tail
        ]
    return True, result


def face(g: Model, theta, role: str) -> dict:
    """Test the augmented form, including constant, linear and crossed terms."""
    try:
        terms = list(sources(g, role))
    except ValueError as exc:
        return {"verified": False, "reason": str(exc)}
    axes = sorted({ONE} | {x for _, _, pair in terms for x in pair})
    q = [[Fraction(0) for _ in axes] for _ in axes]
    for k, sign, (a, b) in terms:
        i, j = axes.index(a), axes.index(b)
        v = Fraction.from_float(float(theta[k])) * sign / 2
        q[i][j] += v
        q[j][i] += v
    positive, diag = pivots(q)
    return {
        "verified": positive,
        "axes": axes,
        "entries": [[str(v) for v in r] for r in q],
        "pivots": diag,
        "indices": [k for k, _, _ in terms],
    }


def linear_blocks(g: Model) -> bool:
    """Peel strongly connected blocks whose rates are affine within the block.

    By induction, continuous bounded inputs and a finite starting state give a
    bounded solution on every compact interval. This makes no asymptotic claim.
    """
    nodes = {s[1:] for f in g.flows for s in f.effects}
    reach = {v: {v} for v in nodes}
    for u, v in g.edges:
        if u in nodes:
            reach[u].add(v)
    for u in sorted(nodes):
        for v in sorted(nodes):
            if u in reach[v]:
                reach[v].update(reach[u])
    return all(
        f.shape == "level"
        and all(sum(x in reach[tag[1:]] for x in f.factors) <= 1 for tag in f.effects)
        for f in g.flows
    )


def assess(t, point: dict | None) -> dict:
    """Return a conservative claim for the specified primary only.

    A failed test is not a claim of reachable negativity. External fields with
    additional functions are ineligible, even if absent from one boundary.
    """
    no = {"verified": False, "finite_horizons": False}
    if (
        not point
        or "readout" in point
        or not point.get("model")
        or point.get("addition") is not None
    ):
        return no | {"reason": "not_plain_flow"}
    b = t.brief
    if any(
        b.task.domains[b.keys[k]] not in ("signed", "unspecified", "nonnegative")
        for k in b.y
    ):
        return no | {"reason": "outside_domain_semantics"}
    info = t.data.info
    if not all(
        isfinite(x) and x > 0 for x in [info["duration"], *info["scale"].values()]
    ):
        raise ValueError("Scaling must be positive and finite")
    g = models.restore(b, point["model"])
    required = states(t, g)
    if not required:
        return no | {"reason": "no_nonnegative_obligation"}
    if any(flow.shape != "level" for flow in g.flows):
        return no | {"reason": "non_polynomial"}
    f = models.build(b, point["model"], None)
    theta = models.allowed(t, f, point["result"]["theta"], False)
    for k in required:
        if k in b.y:
            if any(not r["targets"][b.keys[k]][0] >= 0 for r in t.rows):
                return no | {"reason": "negative_observed_start"}
        elif theta[f.initials[f.states.index(k)]] < 0:
            return no | {"reason": "negative_stock_start"}
    findings = {k: face(g, theta, k) for k in required}
    ok = all(v["verified"] for v in findings.values())
    return {
        "verified": ok,
        "finite_horizons": linear_blocks(g),
        "reason": "nonnegative_on_existence_interval" if ok else "unproved_source",
        "faces": findings,
    }
