"""Two single-look tests on contrasts implied by absent graph paths.

The Gaussian rule integrates out arbitrary common levels. The sign rule uses
disjoint event pairs and preserves each temporal vector. Select one rule
before examining outcomes. Both return simultaneous restrictions on graphs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import log, sqrt

import numpy as np
from scipy.special import logsumexp

from . import causal_assess, closure, projection

PAIR_CAP = 10
EXACT_SIZE = 14


def center(x: np.ndarray, g: projection.Projection) -> np.ndarray:
    """Subtract anchors before summing, preventing spurious spread at high levels."""
    rows = projection._rows(x, len(g.inverse))
    anchor = g.order[g.offsets][g.inverse]
    a = rows - rows[:, anchor]
    return g.residual(a, g.reduce(a))


def marginal(law: projection.Mixture, labels: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gaussian likelihood ratio on the subspace of forced differences only."""
    group = projection.Projection.build(labels)
    ry = center(y, group)
    rm = center(law.means, group)
    if not group.dimensions:
        return np.zeros(len(ry))
    rr = np.einsum("ij,ij->i", ry, ry)
    terms = []
    for m, w, scale in zip(rm, law.log_weights, law.sd, strict=True):
        # Expanded form avoids subtracting two large observation norms.
        z = scale**-2
        terms.append(
            w
            - group.dimensions * log(scale)
            + 0.5 * (1 - z) * rr
            + z * (ry @ m - 0.5 * (m @ m))
        )
    lr = logsumexp(np.stack(terms), axis=0)
    if not np.isfinite(lr).all():
        raise ArithmeticError("Unresolved projected likelihood")
    return lr


def separated(value: np.ndarray, alpha: float) -> np.ndarray:
    """Leave boundary and nonfinite scores unresolved."""
    threshold = projection.threshold(alpha)
    return np.isfinite(value) & (
        value > threshold + 1.0e-10 * (1 + np.abs(value) + threshold)
    )


def matching(
    n: int, weights: dict[tuple[int, int], float], cap: int = PAIR_CAP
) -> tuple[tuple[int, int], ...]:
    """Solve positive-weight capped matching exactly for small designs.

    Larger designs use descending greedy with a one-half guarantee for the
    matching objective only. Both routines have deterministic tie handling.
    """
    if (
        type(n) is not int
        or n < 0
        or type(cap) is not int
        or not 0 <= cap <= PAIR_CAP
        or any(
            not 0 <= i < j < n or w < 0 or not np.isfinite(w)
            for (i, j), w in weights.items()
        )
    ):
        raise ValueError("Invalid matching problem")
    edges = {pair: w for pair, w in weights.items() if w > 0}
    if n > EXACT_SIZE:
        picked, used = [], set()
        for i, j in sorted(edges, key=lambda e: (-edges[e], e)):
            if len(picked) >= cap:
                break
            if i not in used and j not in used:
                picked.append((i, j))
                used.update((i, j))
        return tuple(sorted(picked))

    @lru_cache(None)
    def solve(mask: int, remaining: int):
        if remaining == 0 or mask.bit_count() < 2:
            return 0.0, ()
        bit = mask & -mask
        i = bit.bit_length() - 1
        rest = mask ^ bit
        total, chosen = solve(rest, remaining)
        other = rest
        while other:
            digit = other & -other
            other ^= digit
            pair = (i, digit.bit_length() - 1)
            if pair in edges:
                weight, tail = solve(rest ^ digit, remaining - 1)
                weight += edges[pair]
                candidate = (pair, *tail)
                if weight > total or (
                    weight == total
                    and (-len(candidate), candidate) < (-len(chosen), chosen)
                ):
                    total, chosen = weight, candidate
        return total, chosen

    return solve((1 << n) - 1, min(cap, n // 2))[1]


@dataclass(frozen=True)
class Pair:
    events: tuple[int, int]
    left: np.ndarray
    right: np.ndarray
    means: np.ndarray
    weight: float


@dataclass(frozen=True)
class Plan:
    """A frozen scoring rule built from A-fitted forecasts and the design of B."""

    edges: tuple[Pair, ...]
    log_weights: np.ndarray
    width: int
    events: int

    @property
    def minimum_p(self) -> float:
        return 2.0 ** -len(self.edges)

    def describe(self) -> dict:
        return {
            "minimum_p": self.minimum_p,
            "matching": "exact" if self.events <= EXACT_SIZE else "greedy",
            "pairs": [e.events for e in self.edges],
            "coordinates": [len(e.left) for e in self.edges],
            "prior_mean_separation": float(sum(e.weight for e in self.edges)),
        }


def pair_plan(
    events: list[dict],
    law: projection.Mixture,
    groups: np.ndarray,
    *,
    cap: int = PAIR_CAP,
) -> Plan:
    """Maximize separation on coordinates forced equal under this intersection.

    Target-major order matches causal_assess._values. Input outcomes after
    initial time are neither needed nor accepted.
    """
    if not events or any("targets" in e for e in events) or (law.sd != 1).any():
        raise ValueError("Expected only the design and unit-variance alternatives")
    sizes = [len(e["time"]) - 1 for e in events]
    offset = np.cumsum([0, *sizes])
    width = sum(sizes)
    scales = len(events[0]["initial"])
    count = width * scales
    if (
        min(sizes) < 1
        or not scales
        or np.shape(groups) != (count,)
        or law.means.shape[1] != count
        or np.asarray(groups).dtype.kind not in "iu"
        or any(sorted(e["initial"]) != sorted(events[0]["initial"]) for e in events)
    ):
        raise ValueError("Mismatched target layout")
    probs = np.exp(law.log_weights)
    pairs = {}
    for i, j in combinations(range(len(events)), 2):
        if not np.array_equal(events[i]["time"], events[j]["time"]):
            continue
        a = (
            width * np.arange(scales)[:, None] + np.arange(offset[i], offset[i + 1])
        ).ravel()
        b = a + offset[j] - offset[i]
        equal = groups[a] == groups[b]
        if not equal.any():
            continue
        a, b = a[equal], b[equal]
        f = (law.means[:, a] - law.means[:, b]) / sqrt(2.0)
        w = float(0.5 * (probs @ np.einsum("ij,ij->i", f, f)))
        pairs[i, j] = Pair((i, j), a, b, f, w)
    selection = matching(len(events), {ij: p.weight for ij, p in pairs.items()}, cap)
    return Plan(
        tuple(pairs[ij] for ij in selection), law.log_weights, count, len(events)
    )


@dataclass(frozen=True)
class SignTest:
    p: np.ndarray
    log_e: np.ndarray


def signs(plan: Plan, y: np.ndarray) -> SignTest:
    """Enumerate every whole-pair sign flip. Count all ties against rejection.

    The first column is identity. The likelihood is a score only. Under the
    null, within-pair exchangeability or independent central symmetry of the
    selected difference vectors gives uniform signs on the finite orbit.
    """
    rows = projection._rows(y, plan.width)
    k = len(plan.edges)
    if not k:
        return SignTest(np.ones(len(rows)), np.zeros(len(rows)))
    if k > PAIR_CAP:
        raise ValueError("Excessive orbit")
    shift = plan.log_weights.copy()
    dot = []
    for p in plan.edges:
        d = (rows[:, p.left] - rows[:, p.right]) / sqrt(2.0)
        shift -= 0.5 * np.einsum("ij,ij->i", p.means, p.means)
        dot.append(d @ p.means.T)
    pattern = 1.0 - 2.0 * ((np.arange(2**k)[None, :] >> np.arange(k)[:, None]) & 1)
    z = np.stack(dot, axis=-1)
    # Bound peak allocation for long batches of simulated assessment cohorts.
    out = []
    batch = max(1, 1_000_000 // (len(shift) * pattern.shape[1]))
    for start in range(0, len(rows), batch):
        block = z[start : start + batch]
        raw = block @ pattern + shift[None, :, None]
        values = logsumexp(raw, axis=1)
        if not np.isfinite(values).all():
            raise ArithmeticError("Unresolved sign orbit")
        margin = 1e-10 * (1 + np.max(np.abs(raw), axis=(1, 2)))
        rank = np.mean(values >= values[:, :1] - margin[:, None], axis=1)
        log_e = values[:, 0] + k * log(2.0) - logsumexp(values, axis=1)
        out.append(np.stack((rank, log_e)))
    return SignTest(*np.hstack(out))


def traverse(
    atoms: tuple, rejected: Callable[[int], bool], *, budget: int = 2048
) -> closure.Constraints:
    """Keep maximal nonrejected intersections and all unvisited subtrees.

    Scores need not be monotone. A single nonrejection blocks every subset.
    """
    if type(budget) is not int or budget < 0 or len(set(atoms)) != len(atoms):
        raise ValueError("Need distinct atoms and a nonnegative budget")
    todo = [(1 << len(atoms)) - 1]
    seen = set()
    allowed = set()
    evaluated = unresolved = 0
    while todo:
        hi = todo.pop()
        if hi in seen or any(hi & b == hi for b in allowed):
            continue
        seen.add(hi)
        if evaluated >= budget:
            unresolved += 1
        else:
            evaluated += 1
            if rejected(hi):
                rest = hi
                while rest:
                    digit = rest & -rest
                    rest ^= digit
                    todo.append(hi ^ digit)
                continue
        allowed = {b for b in allowed if b & hi != b}
        allowed.add(hi)
    return closure.Constraints(
        tuple(atoms), tuple(sorted(allowed)), evaluated, 0, unresolved
    )


def assess(
    design: list[dict],
    env: causal_assess.EqualityEnvelope,
    law: projection.Mixture,
    data: np.ndarray,
    *,
    rule: str,
    alpha: float = 0.025,
    budget: int = 2048,
) -> tuple[closure.Constraints, dict]:
    """Single assessment. Attach the local evidence to each tested intersection."""
    if rule not in {"paired", "marginal"} or np.shape(data) != (env.n,):
        raise ValueError("Need a rule and exactly one cohort")
    projection.threshold(alpha)
    atoms = closure.inventory(env)
    evidence = {}

    def rejected(k):
        group = env.partition(causal_assess.closed(closure.decode(atoms, k)))
        if rule == "paired":
            plan = pair_plan(design, law, group)
            stat = signs(plan, data)
            verdict = bool(stat.p[0] <= alpha)
            item = plan.describe() | {
                "p": float(stat.p[0]),
                "log_e": float(stat.log_e[0]),
            }
        else:
            value = marginal(law, group, data)
            verdict = bool(separated(value, alpha)[0])
            item = {
                "log_e": float(value[0]),
                "contrasts": int(env.n - len(np.unique(group))),
            }
        evidence[str(k)] = item | {"local_rejection": verdict}
        return verdict

    return traverse(atoms, rejected, budget=budget), evidence
