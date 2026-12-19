"""Select event pairs for detection power under a working predictive mixture.

The test fixes the smallest number of independent signs able to reject.
Conditional sign symmetry is sufficient for validity. A separate Gaussian
working model motivates the allocation and predicts power, never the risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, sqrt

import numpy as np
from scipy.special import log_ndtr, logsumexp

from . import causal_assess, closure, invariant, projection


@dataclass(frozen=True)
class Edge:
    events: tuple[int, int]
    left: np.ndarray
    right: np.ndarray
    direction: np.ndarray
    log_success: np.ndarray


@dataclass(frozen=True)
class Design:
    width: int
    needed: int
    pairs: tuple[Edge, ...]
    exact: bool
    log_lower: float | None
    log_working_power: float | None

    def report(self):
        return {
            "required_pairs": self.needed,
            "selected_pairs": [list(p.events) for p in self.pairs],
            "maximum_weight_solved": self.exact,
            "working_power": None
            if self.log_working_power is None
            else float(np.exp(self.log_working_power)),
            "working_lower_bound": None
            if self.log_lower is None
            else float(np.exp(self.log_lower)),
        }


def needed(alpha: float) -> int:
    """Smallest h with 1 / 2**h at most the chosen level."""
    projection.threshold(alpha)
    return next(
        (i for i in range(1, invariant.PAIR_CAP + 1) if 2.0**-i <= alpha),
        invariant.PAIR_CAP + 1,
    )


def candidates(
    design: list[dict],
    env: causal_assess.EqualityEnvelope,
    law: projection.Mixture,
    labels: np.ndarray,
) -> list[Edge]:
    """Only aligned, null-equal coordinates can supply a direction.

    Exact zero in the prior mean yields no sign bet. The omitted coordinates
    and matching are functions solely of the frozen law and the design.
    """
    if (
        not design
        or any("targets" in r for r in design)
        or (law.sd != 1).any()
        or law.means.shape[1] != env.n
        or labels.shape != (env.n,)
    ):
        raise ValueError(
            "Require aligned pre-issued design and named unit-scale forecasts"
        )
    ends = np.cumsum([len(r["time"]) - 1 for r in design])
    if ends[-1] * len(env.sd) != env.n or (np.diff(np.r_[0, ends]) < 1).any():
        raise ValueError("Event length mismatch")
    # Each group in the design covers a disjoint set of coordinates for a pair.
    index = {}
    for _, left, right in env.groups:
        keep = labels[left] == labels[right]
        if not keep.any():
            continue
        i, j = (
            int(ends.searchsorted(ix[0] % ends[-1], side="right"))
            for ix in (left, right)
        )
        index.setdefault((i, j), []).append((left[keep], right[keep]))
    rows = []
    pi = np.exp(law.log_weights)
    for ev, slices in sorted(index.items()):
        a, b = (np.concatenate(cols) for cols in zip(*slices, strict=True))
        m = (law.means[:, a] - law.means[:, b]) / sqrt(2.0)
        f = pi @ m
        norm = np.linalg.norm(f)
        if not np.isfinite(norm):
            raise ArithmeticError("Unresolved forecast direction")
        if norm <= 1e-12:
            continue
        direction = f / norm
        scores = log_ndtr(m @ direction)
        if not np.isfinite(scores).all():
            raise ArithmeticError("Unresolved Gaussian design")
        rows.append(Edge(ev, a, b, direction, scores))
    return rows


def optimize(
    n: int, width: int, pairs: list[Edge], log_weights: np.ndarray, h: int
) -> Design:
    """Optimize a Jensen lower bound on mixture detection probability.

    Force maximum cardinality up to h before maximizing the secondary score.
    One missing sign can destroy power even for near-perfect predictions.
    """
    if h < 1 or n < 1 or width < 1:
        raise ValueError("Invalid design")
    exact = n <= invariant.EXACT_SIZE
    if h > invariant.PAIR_CAP or n < 2 * h:
        return Design(width, h, (), n < 2 * h, None, None)
    lookup = {p.events: p for p in pairs}
    if len(lookup) != len(pairs):
        raise ValueError("Ambiguous event pair")
    pi = np.exp(log_weights)
    scores = {p.events: float(pi @ p.log_success) for p in pairs}
    unit = max(1.0, max((-s for s in scores.values()), default=0.0))
    w = {ev: (h + 1) + score / unit for ev, score in scores.items()}
    selected = tuple(lookup[e] for e in invariant.matching(n, w, h))
    if len(selected) < h:
        return Design(width, h, selected, exact, None, None)
    aggregate = np.sum([p.log_success for p in selected], axis=0)
    lower = float(pi @ aggregate)
    mixture = float(logsumexp(log_weights + aggregate))
    return Design(width, h, selected, exact, min(lower, 0.0), min(mixture, 0.0))


def prepare(
    events: list[dict],
    env: causal_assess.EqualityEnvelope,
    law: projection.Mixture,
    labels: np.ndarray,
    alpha: float,
) -> Design:
    h = needed(alpha)
    pairs = candidates(events, env, law, labels) if 2 * h <= len(events) else []
    return optimize(len(events), env.n, pairs, law.log_weights, h)


def p_values(plan: Design, observations: np.ndarray) -> np.ndarray:
    """Conservative exact sign test, including tied or very small contrasts."""
    data = projection._rows(observations, plan.width)
    if len(plan.pairs) < plan.needed:
        return np.ones(len(data))
    h = plan.needed
    votes = np.zeros(len(data), dtype=int)
    for p in plan.pairs:
        d = (data[:, p.left] - data[:, p.right]) / sqrt(2.0)
        margin = 1e-10 * (1 + np.abs(d) @ np.abs(p.direction))
        scores = d @ p.direction
        if not np.isfinite(scores).all():
            raise ArithmeticError("Unresolved orbit")
        votes += scores > margin
    tail = np.cumsum([comb(h, i) for i in range(h, -1, -1)])[::-1] / 2**h
    return tail[votes]


def assess(
    events: list[dict],
    env: causal_assess.EqualityEnvelope,
    law: projection.Mixture,
    data: np.ndarray,
    *,
    alpha: float = 0.025,
    budget: int = 2048,
) -> tuple[closure.Constraints, dict]:
    """One assessment. Local p-values require the global closed-test traversal."""
    if np.shape(data) != (env.n,):
        raise ValueError("Supply one confirmation cohort")
    projection.threshold(alpha)
    atoms = closure.inventory(env)
    evidence = {}
    cache = {}

    def reject(mask):
        g = env.partition(causal_assess.closed(closure.decode(atoms, mask)))
        key = g.tobytes()
        if key not in cache:
            plan = prepare(events, env, law, g, alpha)
            p = float(p_values(plan, data)[0])
            cache[key] = plan.report() | {"p": p, "local_rejection": p <= alpha}
        evidence[str(mask)] = cache[key]
        return cache[key]["local_rejection"]

    return invariant.traverse(atoms, reject, budget=budget), evidence
