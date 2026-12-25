"""Solve the finite, observable block allocation problem on prior training tasks."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from functools import cache

import numpy as np

from . import lattice as t
from . import market as m

UNIT = 10**12


def utility(error):
    """Bounded, monotone reward using the minimum internal normalized error."""
    return 1 / (1 + error)


def address(world: t.World, tree: dict) -> int:
    """Independent table check for an implementable decision policy."""
    node = tree
    idx = 0
    for level in range(t.ROUNDS):
        if "ask" in node:
            bit = 1 << m.QUESTIONS.index(node["ask"])
            node = node["yes" if int(world.signals[level][idx]) & bit else "no"]
        idx = t.ACTIONS * idx + node["d"]
        if level < t.ROUNDS - 1:
            node = node["next"]
    return idx


@dataclass(frozen=True)
class Result:
    score: int
    size: int
    policy: dict

    @property
    def priority(self) -> tuple:
        return self.score, -self.size


def weighting(groups: list[str]) -> np.ndarray:
    """Integral group weights. Seeds and sensors share one system vote."""
    sizes = Counter(groups)
    if not sizes:
        raise ValueError("No calibration systems")
    n = math.lcm(*sizes.values())
    if len(sizes) * n * UNIT >= 2**63:
        raise ValueError("Unsafe integer sum")
    return np.asarray([n // sizes[g] for g in groups], dtype=np.int64)


def fit(worlds: list[t.World], groups: list[str], *, questions=m.QUESTIONS) -> dict:
    """Maximize weighted empirical utility over all admitted feedback trees.

    One yes/no test may be asked at a boundary, after observing the most
    recent block. Its two children may choose different actions. A zero-test
    node just advances an action. No penalty constants or learned cutoffs.
    """
    if len(worlds) != len(groups) or not groups:
        raise ValueError("Need previously observed systems")
    weights = weighting(groups)
    total = int(weights.sum()) * UNIT
    raw = np.stack([w.reserve for w in worlds])
    if (
        not np.isfinite(raw).all()
        or np.any(raw < 0)
        or raw.shape != (len(worlds), t.ACTIONS**t.ROUNDS)
    ):
        raise ValueError("Invalid historical targets")
    scores = np.rint(UNIT * utility(raw)).astype(np.int64) * weights[:, None]
    masks = [np.stack([w.signals[i] for w in worlds]) for i in range(t.ROUNDS)]
    tests = [(q, 1 << m.QUESTIONS.index(q)) for q in questions]
    actions = tuple(reversed(range(t.ACTIONS)))
    all_rows = tuple(range(len(worlds)))

    @cache
    def choose(i: int, prefix: int, rows: tuple) -> Result:
        # Once the last allocation has been made, no future observations remain.
        if i == t.ROUNDS - 1:
            j = prefix * t.ACTIONS
            vals = scores[list(rows), j : j + t.ACTIONS].sum(axis=0)
            d = next(k for k in actions if vals[k] == vals.max())
            return Result(int(vals[d]), 0, {"d": d})
        opts = []
        for k in actions:
            z = observe(i + 1, t.ACTIONS * prefix + k, rows)
            opts.append(Result(z.score, z.size, {"d": k, "next": z.policy}))
        return max(opts, key=lambda z: z.priority)

    @cache
    def observe(i: int, prefix: int, rows: tuple) -> Result:
        best = choose(i, prefix, rows)
        if len(rows) == 1:
            return best
        flags = masks[i][:, prefix]
        for name, bit in tests:
            yes = tuple(k for k in rows if int(flags[k]) & bit)
            if not yes or len(yes) == len(rows):
                continue
            no = tuple(k for k in rows if not int(flags[k]) & bit)
            a = choose(i, prefix, yes)
            b = choose(i, prefix, no)
            z = Result(
                a.score + b.score,
                1 + a.size + b.size,
                {"ask": name, "yes": a.policy, "no": b.policy},
            )
            if z.priority > best.priority:
                best = z
        return best

    def check(z: Result):
        actual = sum(int(scores[j, address(w, z.policy)]) for j, w in enumerate(worlds))
        if z.score != actual:
            raise ValueError("Tree replay differs")
        return {"policy": z.policy, "questions": z.size, "utility": z.score / total}

    trained = choose(0, 0, all_rows)
    pre = t.ROUNDS - 1
    protected = observe(pre, t.block_address((m.WIDTH,) * pre), all_rows)
    guarded = protected.policy
    for _ in range(pre):
        guarded = {"d": m.WIDTH, "next": guarded}
    splits = [t.block_address(t.blocks(k)) for k in range(m.BUDGET + 1)]
    values = scores.sum(axis=0)
    fixed = max(range(len(splits)), key=lambda i: (values[splits[i]], i))
    fixed_score = int(values[splits[fixed]])
    ceiling = int(scores.max(axis=1).sum())
    if not fixed_score <= int(values.max()) <= trained.score <= ceiling:
        raise ValueError("Feedback bound failed")
    result = {
        "systems": len(set(groups)),
        "scenarios": len(worlds),
        "fixed": {"policy": {"split": fixed}, "utility": fixed_score / total},
        "schedule_utility": int(values.max()) / total,
        "learned": check(trained),
        "guarded": check(Result(protected.score, protected.size, guarded)),
        "ceiling": ceiling / total,
        "eighteen": int(values[splits[18]]) / total,
        "states": {
            "action": choose.cache_info().currsize,
            "feedback": observe.cache_info().currsize,
        },
    }
    choose.cache_clear()
    observe.cache_clear()
    return result
