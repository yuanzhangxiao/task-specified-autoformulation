"""Exactly balance small sets of commands, then keep similar waveforms together."""

from __future__ import annotations

from collections import defaultdict
from functools import cache
from itertools import combinations
from math import fsum, isfinite

import numpy as np


def commands(rows):
    """Use only event identifiers, time and external inputs. Compare at all knots."""
    cases = {}
    labels = None
    for r in rows:
        if set(r) != {"trajectory_id", "time", "inputs"}:
            raise ValueError("Unexpected field in input-only data")
        k = r["trajectory_id"]
        t = np.array(r["time"], float)
        if (
            k in cases
            or not isinstance(k, str)
            or t.ndim != 1
            or len(t) < 2
            or (not np.all(np.diff(t) > 0.0) or not np.all(np.isfinite(t)))
        ):
            raise ValueError("Invalid schedule or repeated id")
        cols = sorted(r["inputs"])
        if not cols or (labels is not None and labels != cols):
            raise ValueError("Expected the same external inputs")
        labels = cols
        u = np.array([r["inputs"][i] for i in cols], float)
        if u.shape != (len(cols), len(t)) or not np.isfinite(u).all():
            raise ValueError("Input and time must align")
        cases[k] = ((t - t[0]) / (t[-1] - t[0]), u)
    if not cases:
        raise ValueError("Empty schedule list")
    knots = np.unique(np.concatenate([t for t, _ in cases.values()]))
    ids = sorted(cases)
    raw = np.array(
        [[np.interp(knots, cases[k][0], v) for v in cases[k][1]] for k in ids]
    )
    lower = raw.min(axis=(0, 2), keepdims=True)
    scale = raw.max(axis=(0, 2), keepdims=True) - lower
    design = np.round((raw - lower) / np.where(scale > 0, scale, 1.0), 12)
    groups = defaultdict(list)
    for i, idx in enumerate(ids):
        groups[tuple(design[i].ravel())].append(idx)
    names = sorted(groups.values(), key=lambda s: (-len(s), s))
    return knots, names, design[[ids.index(x[0]) for x in names]]


def distances(t, values):
    """Exact squared L2 on piecewise-linear curves up to floating point rounding."""
    pair = np.zeros((len(values), len(values)))
    dt = np.diff(t) / 3
    for i, j in combinations(range(len(values)), 2):
        d = values[i] - values[j]
        a, b = d[:, :-1], d[:, 1:]
        v = fsum(float(x) for x in ((a * a + a * b + b * b) * dt).ravel())
        if not isfinite(v):
            raise ValueError("Nonfinite command distance")
        pair[i, j] = pair[j, i] = v
    return pair


def _least_squares_size(count, k):
    """Best sum of squared bin sizes when every event may move independently."""
    a, b = divmod(count, k)
    return (k - b) * a * a + b * (a + 1) ** 2


def _sorted_bins(weights, groups):
    bins = [[] for _ in range(groups)]
    counts = [0] * groups
    for i in sorted(range(len(weights)), key=lambda q: (-weights[q], q)):
        which = min(range(groups), key=lambda j: counts[j])
        bins[which].append(i)
        counts[which] += weights[i]
    return tuple(tuple(sorted(g)) for g in bins)


def partition(weights, dist, groups=4):
    """Minimize imbalance, then within-group dispersion, exactly for small rosters."""
    n = len(weights)
    if (
        min(n, groups) < 2
        or groups > n
        or not all(type(x) is int and x > 0 for x in weights)
    ):
        raise ValueError("Not enough distinct designs or invalid weights")
    if np.shape(dist) != (n, n) or not np.all(np.isfinite(dist)) or np.min(dist) < 0:
        raise ValueError("Invalid dissimilarities")

    def value(g):
        weight = sum(weights[i] for i in g)
        return (
            fsum(weights[i] * weights[j] * dist[i, j] for i, j in combinations(g, 2))
            / weight
        )

    def cost(bins):
        return (
            sum(sum(weights[i] for i in g) ** 2 for g in bins),
            fsum(value(g) for g in bins),
            bins,
        )

    greedy = _sorted_bins(weights, groups)
    if n > 16:
        # Keep a reproducible, explicitly approximate result for large panels.
        best = cost(greedy)
        while True:
            old = best
            for i, j in combinations(range(groups), 2):
                a, b = old[2][i], old[2][j]
                for x in a:
                    for y in b:
                        candidate = list(old[2])
                        candidate[i] = tuple(sorted((set(a) - {x}) | {y}))
                        candidate[j] = tuple(sorted((set(b) - {y}) | {x}))
                        best = min(best, cost(tuple(candidate)))
            if best[:2] >= old[:2]:
                return old, "greedy_swaps"
    max_cost = cost(greedy)[0]

    @cache
    def solve(mask, k, budget):
        items = tuple(i for i in range(n) if mask & (1 << i))
        total = sum(weights[i] for i in items)
        if len(items) < k or _least_squares_size(total, k) > budget:
            return None
        if k == 1:
            return cost((items,))
        best = None
        for size in range(1, len(items) - k + 2):
            # The first remaining design fixes the next block up to permutation.
            minimum = weights[items[0]] + size - 1
            if minimum * minimum > budget:
                break
            if (
                minimum * k > total
                and minimum * minimum + _least_squares_size(total - minimum, k - 1)
                > budget
            ):
                break
            for subset in combinations(items[1:], size - 1):
                g = (items[0], *subset)
                weight = sum(weights[i] for i in g)
                left = budget - weight * weight
                if _least_squares_size(total - weight, k - 1) > left:
                    continue
                other = solve(mask ^ sum(1 << i for i in g), k - 1, left)
                if other is not None:
                    v = (
                        weight * weight + other[0],
                        value(g) + other[1],
                        (g, *other[2]),
                    )
                    if best is None or v < best:
                        best = v
        return best

    result = solve((1 << n) - 1, groups, max_cost)
    if result is None:
        raise ValueError("Initial feasible assignment was lost")
    return cost(result[2]), "subset_dp"


def group(rows, count=4):
    t, ids, values = commands(rows)
    count = min(count, len(ids))
    if count < 2:
        raise ValueError("No distinct input schedules")
    score, method = partition(list(map(len, ids)), distances(t, values), count)
    return {
        "method": method,
        "distinct": ids,
        "size_cost": score[0],
        "dispersion": score[1],
        "folds": [sorted(k for i in g for k in ids[i]) for g in score[2]],
    }
