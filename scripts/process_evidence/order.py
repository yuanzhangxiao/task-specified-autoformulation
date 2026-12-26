"""Certify a training-error floor for order-preserving signed ODE graphs.

With common starts, ordered forcing prefixes and an orthant making every
off-diagonal derivative nonnegative, comparison orders the outputs. Project at
each time onto the resulting partial order. Any nonnegative dual weights give
a valid lower bound, even when the numerical projection is inexact.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np
from scipy.optimize import nnls

from scripts.controlled_recovery import design
from scripts.feedback_paths.graph import Model
from scripts.feedback_paths.public import Brief
from scripts.joint_construction import bounds, requirements
from scripts.joint_construction.order_limit import integer_scale


def orientation(m: Model, obs: bounds.Observations, driver: str) -> dict[str, int]:
    """Either exhibit a consistent sign change or make no claim.

    Self derivatives need no restriction. A product with unknown sign, two
    opposed paths or an inconsistent cycle blocks this sufficient condition.
    """
    signs = requirements.possible(m, obs)
    oriented = {driver: 1}
    todo = [driver]
    while todo:
        now = todo.pop()
        for (u, t), values in sorted(signs.items()):
            if u != now or u == t:
                continue
            if len(values) != 1:
                return {}
            sign = oriented[u] * next(iter(values))
            if t in oriented and oriented[t] != sign:
                return {}
            if t not in oriented:
                oriented[t] = sign
                todo.append(t)
    return oriented


def exact_face(y: list[int], pairs: list[tuple[int, int]], dual: np.ndarray):
    """Prove optimality on a proposed equality forest by exact flow balance.

    Project onto the ties, then route each vertex's displacement along
    active edges. Reject unless the routing is nonnegative and all order
    inequalities hold, including edges outside the proposed face.
    """
    adjacent = [[] for _ in y]
    for (hi, lo), weight in zip(pairs, dual, strict=True):
        if weight > 0:
            adjacent[hi].append((lo, -1))
            adjacent[lo].append((hi, 1))
    level = [None] * len(y)
    loss = Fraction()
    for root in range(len(y)):
        if level[root] is not None:
            continue
        nodes = [root]
        parent = {root: (None, 0)}
        for current in nodes:
            for j, sign in adjacent[current]:
                if j not in parent:
                    nodes.append(j)
                    parent[j] = (current, sign)
        size = len(nodes)
        total = sum(y[i] for i in nodes)
        net = {i: total - y[i] * size for i in nodes}
        for i in nodes[:0:-1]:
            j, sign = parent[i]
            if net[i] * sign < 0:
                return None
            net[j] += net[i]
        if net[root] != 0:
            raise ArithmeticError("Unbalanced component")
        mean = Fraction(total, size)
        for i in nodes:
            level[i] = mean
        loss += sum(y[i] ** 2 for i in nodes) - total * mean
    if all(level[i] >= level[j] for i, j in pairs):
        return loss
    return None


def projection(
    values: list[float], pairs: list[tuple[int, int]]
) -> tuple[Fraction, bool]:
    """Certify ||x-y||^2 for x[high]>=x[low]. Do not sum overlapping pairs."""
    if not np.isfinite(values).all() or any(
        not (0 <= hi < len(values) and 0 <= lo < len(values)) or hi == lo
        for hi, lo in pairs
    ):
        raise ValueError("Invalid comparison")
    if not pairs or all(values[high] >= values[low] for high, low in pairs):
        return Fraction(0), True
    # Centering changes neither the constraints nor the dual objective.
    data = np.asarray(values, dtype=float)
    cols = np.zeros((len(data), len(pairs)))
    for k, (hi, lo) in enumerate(pairs):
        cols[hi, k], cols[lo, k] = 1.0, -1.0
    try:
        dual = nnls(cols, data.mean() - data, maxiter=20 * len(pairs))[0]
    except (RuntimeError, np.linalg.LinAlgError):
        dual = np.zeros(len(pairs))
    if not np.isfinite(dual).all() or (dual < 0).any():
        raise ValueError("Invalid dual coefficients")
    scale, (y, weights) = integer_scale([values, dual.tolist()])
    exact = exact_face(y, pairs, dual)
    if exact is not None:
        return exact / scale**2, True
    shift = [0] * len(data)
    for weight, (hi, lo) in zip(weights, pairs, strict=True):
        shift[hi] += weight
        shift[lo] -= weight
    value = -sum(s * (s + 2 * a) for s, a in zip(shift, y, strict=True))
    primal = [a + s for a, s in zip(y, shift, strict=True)]
    tight = all(
        primal[i] >= primal[j] and (not w or primal[i] == primal[j])
        for (i, j), w in zip(pairs, weights, strict=True)
    )
    return Fraction(max(0, value), scale**2), tight


def aligned(events: list[design.Event], source: str):
    """Return the ordered pairs at each knot under piecewise linear forcing."""
    n = events[0].time.size
    pairs = [[] for _ in range(n)]
    for i, j in combinations(range(len(events)), 2):
        a, b = events[i], events[j]
        if a.fixed != b.fixed or any(
            x[0] != b.targets[k][0] for k, x in a.targets.items()
        ):
            continue
        same = np.ones(n, dtype=bool)
        for s in a.signals.keys() - {source}:
            same &= a.signals[s] == b.signals[s]
        for hi, lo in ((i, j), (j, i)):
            ok = same & (events[hi].signals[source] >= events[lo].signals[source])
            for index in np.flatnonzero(np.logical_and.accumulate(ok)[1:]) + 1:
                pairs[index].append((hi, lo))
    return pairs


@dataclass(frozen=True)
class Certificate:
    source: str
    target: str
    direction: int
    floor: Fraction
    details: dict

    def summary(self):
        return {
            "source": self.source,
            "target": self.target,
            "direction": self.direction,
            "nmse": float(self.floor),
            "exact_dual": str(self.floor),
            **self.details,
        }


def build(b: Brief, rows: list[dict], sd: dict, *, clean: bool) -> list[Certificate]:
    """Use only exact training trajectories and the shared-preparation contract."""
    if not clean or b.task.initialization != "common_hidden_preparation":
        return []
    data = [design.event(b, row) for row in rows]
    if not data or any(not np.array_equal(v.time, data[0].time) for v in data):
        return []
    n = data[0].time.size - 1
    if n < 1:
        raise ValueError("No measured increments")
    out = []
    for s in b.u:
        if b.keys[s] not in data[0].signals:
            continue
        constraints = aligned(data, b.keys[s])
        for t in b.y:
            name = b.keys[t]
            y = np.array([e.targets[name] for e in data])
            if not 0 < sd[name] < np.inf:
                raise ValueError("Invalid training scale")
            for sign in (1, -1):
                floor = Fraction()
                peak = 0.0
                worst = None
                violations = tight = 0
                for k, pairs in enumerate(constraints):
                    v = sign * y[:, k]
                    lower, exact = projection(v.tolist(), pairs)
                    floor += lower
                    tight += int(exact and k > 0)
                    for hi, lo in pairs:
                        gap = float(v[lo] - v[hi])
                        violations += int(gap > 0)
                        if gap > peak:
                            peak = gap
                            worst = {
                                "higher": hi,
                                "lower": lo,
                                "index": k,
                                "gap": gap,
                                "time": float(data[0].time[k]),
                            }
                divisor = len(b.y) * n * len(rows) * Fraction(float(sd[name])) ** 2
                details = {
                    "worst": worst,
                    "violations": violations,
                    "tight_intervals": tight,
                    "knots": n,
                }
                out.append(Certificate(s, t, sign, floor / divisor, details))
    return out


def bound(
    m: Model, obs: bounds.Observations, certificates: list[Certificate]
) -> Fraction:
    """Across sources, only count the strongest floor for a given target."""
    floors = {}
    if obs.clean:
        for c in certificates:
            if orientation(m, obs, c.source).get(c.target) == c.direction:
                floors[c.target] = max(c.floor, floors.get(c.target, Fraction()))
    return sum(floors.values(), Fraction())
