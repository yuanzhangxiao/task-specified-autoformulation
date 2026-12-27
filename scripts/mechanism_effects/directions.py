"""Enclose signs analytically on a forward-invariant product of half-lines.

A set records possible nonzero signs. For example {+1} allows zero. A union
of both signs is inconclusive. It does not demonstrate a reversal.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from scripts.feedback_paths import graph, integrate
from scripts.process_evidence import coordinates

from . import linear, walks
from .system import System
from .variations import Blocks, blocks
from .walks import BOTH, EMPTY, POS, Signs, compose, signs


def _activation(shape: str, x: Signs, slope: bool) -> Signs:
    if shape in ("level", "sat", "tanh", "log"):
        return POS if slope else x
    if shape == "hill":
        return x if slope else (POS if x else EMPTY)
    if shape == "inhibit":
        return compose(walks.NEG, x) if slope else POS
    if shape == "sin":
        if not x:
            return POS if slope else EMPTY
        return BOTH
    raise ValueError("No derivative rule for this operation")


def factor(f: graph.Flow, domains: dict[str, Signs], wrt: str | None = None) -> Signs:
    """Apply the product rule, including multiple occurrences of the same factor."""
    modes = [f.shape if i == 0 else "level" for i in range(len(f.factors))]
    slots = (
        (None,)
        if wrt is None
        else tuple(j for j, key in enumerate(f.factors) if key == wrt)
    )
    result = EMPTY
    for j in slots:
        result |= compose(
            *(
                _activation(modes[i], domains[key], j == i)
                for i, key in enumerate(f.factors)
            )
        )
    return result


def _range(x: np.ndarray) -> Signs:
    return signs(x.min(), x.max())


def _terms(model, gains):
    for f, v in zip(model.flows, gains, strict=True):
        for end in f.effects:
            yield end[1:], signs(v if end.startswith("+") else -v), f


def invariant(model, gains, initial: dict[str, Signs]) -> dict[str, Signs]:
    """Close the signs at x_i=0 until no outward boundary terms remain."""
    current = initial.copy()
    terms = list(_terms(model, gains))
    while True:
        extended = current.copy()
        for target, sign, flow in terms:
            if current[target] != BOTH:
                boundary = current | {target: EMPTY}
                extended[target] |= compose(sign, factor(flow, boundary))
        if extended == current:
            return extended
        current = extended


@dataclass(frozen=True)
class Bounds:
    # Index keys by destination and source. The final block is hidden.
    slopes: dict[tuple[str, str], Signs]
    hidden: tuple[str, ...]
    domain: dict[str, Signs]

    def path(self, source: str, target: str):
        z = self.hidden

        def get(t, s):
            return self.slopes.get((t, s), EMPTY)

        sketch = walks.propagate(
            [[get(t, s) for s in z] for t in z],
            [get(t, source) for t in z],
            [get(target, s) for s in z],
        )
        return {"direct": walks.name(get(target, source)), "memory": sketch["complete"]}


def field_bounds(brief, mesh: integrate.Mesh, model: graph.Model, theta) -> Bounds:
    """Infer joint invariance from measured and fitted hidden starts, never names."""
    field = integrate.Field.build(brief, model)
    p = np.asarray(theta, dtype=float)
    if (
        p.shape != (field.count,)
        or not np.isfinite(p).all()
        or any(p[i] <= 0 for i in field.widths.values())
    ):
        raise ValueError("Invalid gain, start or width")
    initial = {
        key: _range(x) for key, x in zip(brief.y, mesh.batch.initials, strict=True)
    }
    initial.update(
        {
            k: signs(field.starts(p)[i])
            for i, k in enumerate(field.states)
            if k in model.z
        }
    )
    for i, key in enumerate(brief.u):
        initial[key] = _range(np.r_[mesh.batch.left[i], mesh.batch.right[i]])
    gains = p[: len(model.flows)]
    region = invariant(model, gains, initial)
    slopes: dict[tuple[str, str], Signs] = {}
    for target, sign, flow in _terms(model, gains):
        for source in flow.factors:
            edge = target, source
            slopes[edge] = slopes.get(edge, EMPTY) | compose(
                sign, factor(flow, region, source)
            )
    return Bounds(slopes, model.z, region)


def observation_bounds(brief, spec: coordinates.Link, theta) -> Bounds:
    """Differentiate the substituted rate g(h(z,u)) and the level h separately."""
    spec.validate(brief)
    p = spec.check(theta)
    z = "z1"
    # The inverse links and supplied-signal transforms are increasing.
    direct = signs(p["response"])
    decreasing = walks.NEG
    if spec.feedback == "quadratic" and spec.link == "linear":
        # A current positive measurement need not stay positive under signed forcing.
        decreasing = BOTH
    return Bounds(
        {
            (spec.target, spec.source): direct,
            (spec.target, z): POS,
            (z, z): decreasing,
            (z, spec.source): compose(decreasing, direct),
        },
        (z,),
        {},
    )


def _constant(expr, all_symbols) -> np.ndarray | None:
    if ca.depends_on(expr, all_symbols):
        return None
    values = np.asarray(ca.evalf(expr))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite coefficient")
    return values


def algebraic_tests(s: System, j: Blocks | None = None):
    """Certify a fixed hidden kernel even when other parts of the ODE vary."""
    j = j if j is not None else blocks(s)
    w = ca.vertcat(s.x, s.signals)
    d = _constant(j.d, w)
    out = {}
    for i, source in enumerate(s.sources):
        b = _constant(j.c[:, i], w)
        for k, target in enumerate(s.y):
            c = _constant(j.b[k, :], w)
            a = _constant(j.a[k, i], w)
            row = {"constant_direct": None if a is None else float(a.item())}
            if d is not None and b is not None and c is not None:
                row["kernel"] = linear.analyze(
                    d.tolist(), b.ravel().tolist(), c.ravel().tolist()
                )
            out[source, target] = row
    return out
