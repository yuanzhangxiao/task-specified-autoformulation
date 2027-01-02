"""Coupled sparse rate recovery with no unobserved state.

Every dynamic predictor remains an integrated state. Measurements provide
integral-matching columns for proposing support and starting gains only.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import lsq_linear

from scripts.feedback_paths import graph, integrate
from scripts.graph_completion import offers, project
from scripts.robust_transfer import models
from scripts.robust_transfer.surgery import Seed

from .edits import MEASURED, Attempt

MODES = (
    ("sat", 0.02),
    ("tanh", 0.15),
    ("sat", 0.5),
    ("hill", 0.5),
    ("level", 1.0),
    ("tanh", 1.0),
)


def pool(t, y: str, shape: str):
    """Raw, product and attenuated contributions in one compact library."""
    if shape not in {k for k, w in MODES}:
        raise ValueError("Unknown nonnegative feature")
    b = t.brief
    stocks = {v for v in b.y if b.task.domains[b.keys[v]] == "nonnegative"}

    def magnitude(k, factors=(), *, free=False):
        args = (k, *factors) if shape == "hill" else (k, k, *factors)
        return graph.Flow(("+" + y,), shape, args, free)

    terms = [
        offers.process(y, (y,), drain=True, free=False),
        offers.process(y, (), free=y not in stocks),
    ]
    for x in b.u:
        if y not in stocks:
            terms.append(offers.process(y, (x,)))
        terms.append(magnitude(x, free=y not in stocks))
        terms.append(offers.process(y, (y, x)))
        terms.append(magnitude(x, (y,), free=True))
    for z in b.y:
        if z != y:
            if z in stocks or y not in stocks:
                terms.append(offers.process(y, (z,), free=y not in stocks))
                for x in b.u:
                    terms.append(magnitude(x, (z,), free=y not in stocks))
                    if y not in stocks:
                        terms.append(offers.process(y, (x, z)))
            else:
                terms.append(magnitude(z))
        terms.append(graph.Flow(("+" + y,), "sat", (z, y), True))
        for x in b.u:
            terms.append(graph.Flow(("+" + y,), "sat", (z, y, x), True))
    return terms


@dataclass(frozen=True)
class Basis:
    score: float
    flows: tuple[graph.Flow, ...]
    gains: tuple[float, ...]


def _column(s, flow, width):
    if not flow.factors:
        return s.weight * s.dt
    a, *other = flow.factors
    x = integrate.shape(flow.shape, s.x[a], width, np)
    for k in other:
        x = x * s.x[k]
    return (1 if flow.effects[0][0] == "+" else -1) * s.weight * s.dt * x.mean(axis=0)


def ladder(s: project.Samples, target: str, mode, efforts):
    """Forward pursuit on increments with a bounded linear solve at each step."""
    t = s.t
    cap = offers.cap(t)
    terms = pool(t, target, mode[0])
    a = np.column_stack([_column(s, f, mode[1]) for f in terms])
    b = s.y[target]
    limit = min(graph.MAX_FLOWS - len(t.brief.y) + 1, len(terms))
    norm = np.maximum(np.linalg.norm(a, axis=0), 1e-12)
    chosen = [0]
    free = np.array([f.free for f in terms])
    for _ in range(limit):
        idx = np.array(chosen)
        x = a[:, idx]
        rhs = lsq_linear(
            x,
            b,
            bounds=(np.where(free[idx], -cap, 0.0), cap * np.ones(len(chosen))),
            method="bvls",
            tol=1e-10,
            max_iter=64,
        )
        efforts["linear_solves"] += 1
        if not rhs.success or not np.isfinite(rhs.x).all():
            efforts["unresolved_linear"] += 1
            return
        r = b - x @ rhs.x
        score = float((r @ r) / s.scale[target])
        yield Basis(
            score, tuple(terms[k] for k in chosen), tuple(float(v) for v in rhs.x)
        )
        c = (r @ a) / norm
        corr = np.where(free, abs(c), c)
        corr[idx] = -np.inf
        k = int(np.argmax(corr))
        if corr[k] <= 0:
            break
        chosen.append(k)


def candidates(problem, efforts):
    """Round-robin across positive feature maps, without any target overrides."""
    models.require_scope(problem.context)
    t = problem.data
    s = project.Samples(t)
    buckets = []
    for mode in MODES:
        width = mode[1]
        rows = []
        ladders = [list(ladder(s, y, mode, efforts)) for y in t.brief.y]
        for choices in product(*ladders):
            terms = tuple(f for c in choices for f in c.flows)
            if len(terms) > graph.MAX_FLOWS:
                continue
            g = models.Observed((), terms)
            try:
                g.validate(t.brief)
            except ValueError:
                efforts["ineligible_measured"] += 1
                continue
            size = sum(f.shape != "level" for f in terms)
            gains = [a for c in choices for a in c.gains]
            theta = [*gains, *([width] * size)]
            scale = max(0.1, 1 - (len(terms) + size) / t.data.reference.size) ** 2
            error = sum(c.score for c in choices) / (len(t.brief.y) * scale)
            seed = Seed(offers.plain(g), theta, None)
            rows.append(
                Attempt(offers.Offer(MEASURED, seed, error), (), f"{mode[0]}-{width}")
            )
        buckets.append(sorted(rows, key=lambda c: c.offer.score))
    for j in range(max(map(len, buckets), default=0)):
        for group in buckets:
            if j < len(group):
                yield group[j]
