"""Exploratory, read-only equality certificate conditional on actual commands.

Only remove a multiplicative term that vanishes on *both* entire interpolation
segments. Propagate possible state differences through arbitrarily many edges
within a segment. Once different, a state is never assumed equal again.
Nothing in this module may supply an edit, a start, a decision or a forecast.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import fsum, isfinite

from scripts.integration_audit.training import edges

from .evidence import Evidence, _common

# For the first factor only. "inhibit" evaluates to 1 at zero.
ZERO_AT_ORIGIN = frozenset(("level", "hill", "sat", "sin", "tanh", "log"))


def _terms(model, addition):
    terms = []
    for flow in model["flows"]:
        factors = flow["factors"]
        start = 0 if flow["shape"] in ZERO_AT_ORIGIN else 1
        terms.append(
            (
                frozenset(factors),
                frozenset(factors[start:]),
                {k[1:] for k in flow["effects"]},
            )
        )
    if addition:
        # Do not use a sampled zero of a learned expression as a proof.
        terms.append(
            (
                frozenset(q["name"] for q in addition["axes"]),
                frozenset(),
                {addition["target"]},
            )
        )
    return terms


def possible(terms, states, inherited, changed, zero):
    """A superset of all coordinates that can differ at the next knot."""
    active = [(f, t) for f, mask, t in terms if mask.isdisjoint(zero)]
    dirty = set(inherited).union(changed)
    while True:
        before = len(dirty)
        for factors, effects in active:
            if not factors.isdisjoint(dirty):
                dirty.update(effects)
        if len(dirty) == before:
            return states.intersection(dirty)


def _merge(groups, i, j):
    """Union transitive equality constraints before projecting measured values."""
    a, b = groups.get(i, {i}), groups.get(j, {j})
    if a is b:
        return
    joined = a | b
    for index in joined:
        groups[index] = joined


def floor(rows, name, sd, ntargets, classes):
    """Weighted projection for each disjoint output-coordinate equality class."""
    sums = []
    half = 0.0
    for k, groups in classes.items():
        for i, indices in groups.items():
            if i != min(indices):
                continue
            start = rows[i]["targets"][name][k]
            ys = [
                (
                    (rows[q]["targets"][name][k] - start) / sd,
                    1 / (len(rows) * ntargets * (len(rows[q]["time"]) - 1)),
                )
                for q in sorted(indices)
            ]
            center = fsum(y * w for y, w in ys) / fsum(w for _, w in ys)
            sums.append(fsum(w * (y - center) ** 2 for y, w in ys))
            half = max(half, (max(ys)[0] - min(ys)[0]) / 2)
    return {"floor": fsum(sums), "half_gap_sd": half}


def study(ev: Evidence, point: dict | None):
    """Profile the same clean deterministic model with arbitrary legal coefficients."""
    if ev.errors or ev.t.noisy:
        raise ValueError("Clean controls only")
    if not point or "model" not in point:
        return {"status": "outside_ode_scope"}
    rows, b = ev.t.rows, ev.t.brief
    model = point["model"]
    terms = _terms(model, point.get("addition"))
    states = set(b.y) | {f"z{i + 1}" for i in range(len(model["hidden"]))}
    if any((f - states - set(b.u)) or (t - states) for f, _, t in terms):
        raise ValueError("Undeclared role in a supplied model")
    signals = [r["inputs"] | r["auxiliaries"] for r in rows]
    by = {y: defaultdict(dict) for y in b.y}
    blocked = {}
    for i, j in combinations(range(len(rows)), 2):
        n = _common(rows[i], rows[j])
        potential = set()
        for k in range(1, n):
            changed, zero = set(), set()
            for u in ev.roles:
                name = b.keys[u]
                a, c = (signals[r][name][k - 1 : k + 1] for r in (i, j))
                if tuple(a) != tuple(c):
                    changed.add(u)
                elif a[0] == a[1] == 0:
                    zero.add(u)
            potential = possible(terms, states, potential, changed, zero)
            if all(y in potential for y in b.y):
                break
            for y in b.y:
                if y in potential:
                    continue
                _merge(by[y][k], i, j)
                gap = abs(
                    rows[i]["targets"][b.keys[y]][k] - rows[j]["targets"][b.keys[y]][k]
                )
                if gap > 2 * ev.radius[y]:
                    item = blocked.setdefault(
                        (y, i, j),
                        {
                            "target": y,
                            "left": i,
                            "right": j,
                            "first": k,
                            "last": k,
                            "count": 0,
                            "peak_sd": 0.0,
                        },
                    )
                    item["last"] = k
                    item["count"] += 1
                    item["peak_sd"] = max(item["peak_sd"], gap / ev.scales[y])
    bounds = {
        y: floor(rows, b.keys[y], ev.scales[y], len(b.y), classes)
        for y, classes in by.items()
    }
    value = fsum(v["floor"] for v in bounds.values())
    original = ev.disclose(edges(model))
    if (
        not isfinite(value)
        or value + 1e-10 * max(1.0, value) < original["floor"]
        or not {w.address() for w in ev.missing(edges(model))} <= set(blocked)
    ):
        raise ArithmeticError("Conditional floor is weaker than ordinary projection")
    result = point.get("result", {})
    if "loss" in result and value > result["loss"] + 1e-8 * max(1.0, value):
        raise ArithmeticError("Equality projection exceeds the fitted objective")
    return {
        "status": "checked",
        "plain": original["floor"],
        "floor": value,
        "by_target": bounds,
        "pairs": [blocked[k] for k in sorted(blocked)],
    }
