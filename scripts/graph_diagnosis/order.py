"""Necessary order of a scalar state when it cannot drive its other ancestors.

Inputs to the test are the observed state, every exogenous input and all
other known initial conditions. No simulated value or fitted coefficient is
used. Assumes exact forcing with linear interpolation between common knots.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from fractions import Fraction as Q

import numpy as np

from .history import _dyadic, _floor_float


def feedback_path(rhs: dict[str, Iterable[str]], target: str) -> bool:
    """Can this state affect one of its own distinct dynamic ancestors?

    Supply the dynamic graph after substituting algebraic definitions.
    Remaining named sources outside the graph must be exogenous.
    """
    if target not in rhs:
        raise ValueError("The observed state must have a differential equation")
    seen = {target}
    todo = list(set(rhs[target]) - seen)
    while todo:
        name = todo.pop()
        if name in seen or name not in rhs:
            continue
        seen.add(name)
        parents = set(rhs[name])
        if target in parents:
            return True
        todo.extend(parents - seen)
    return False


def _isotonic(group: list[int], start: tuple[int, ...], now: tuple[int, ...]) -> Q:
    """Exact squared distance to ordered outputs, with tied starts grouped."""
    tied: dict[int, list[int]] = defaultdict(list)
    for i in group:
        tied[start[i]].append(now[i])
    blocks: list[tuple[int, int]] = []
    for ys in tied.values():
        s, n = sum(ys), len(ys)
        while blocks and blocks[-1][0] * n > s * blocks[-1][1]:
            total, number = blocks.pop()
            s += total
            n += number
        blocks.append((s, n))
    return Q(sum(now[i] ** 2 for i in group)) - sum(Q(s * s, n) for s, n in blocks)


def audit(
    clock,
    commands,
    outputs,
    *,
    common_hidden: bool,
    other_starts=None,
) -> dict:
    """Report necessary conditions for reproducing one measured differential state.

    Group by complete forcing prefix and by all other initial readings.
    Keep equality contradictions separate from crossings of unequal starts.
    The results apply to common hidden initials independent of the reading.
    The lower bounds refer to exact measured initializations and to equal
    weights per event and post-initial knot.
    """
    if common_hidden is not True:
        return {"applicable": False, "reason": "Unverified common hidden start"}
    t, u, y = (np.asarray(a, dtype=float) for a in (clock, commands, outputs))
    if (
        t.ndim != 1
        or t.size < 2
        or not np.all(np.diff(t) > 0)
        or u.ndim < 2
        or not u.size
        or u.shape[-1] != len(t)
        or y.shape != (len(u), len(t))
    ):
        raise ValueError("Require inputs and outputs on a common increasing grid")
    n, width = y.shape
    extra = (
        np.empty((n, 0))
        if other_starts is None
        else np.asarray(other_starts, dtype=float)
    )
    if (
        extra.ndim < 1
        or len(extra) != n
        or not all(np.isfinite(x).all() for x in (t, u, y, extra))
    ):
        raise ValueError("Nonfinite or inconsistent observations")
    u = u.reshape(n, -1, width)
    history = [tuple(row) for row in extra.reshape(n, -1)]
    values, scale = _dyadic(y.ravel())
    start = values[::width]
    roster = sorted(range(n), key=start.__getitem__)
    variance = Q(
        len(values) * sum(z * z for z in values) - sum(values) ** 2,
        (scale * len(values)) ** 2,
    )
    total = Q()
    largest = {"crossing": 0, "equal_start": 0}
    witnesses = dict.fromkeys(largest)
    matched = varying = 0
    for k in range(width):
        labels = {}
        groups = defaultdict(list)
        for i in roster:
            key = (history[i], tuple(u[i, :, k]))
            history[i] = labels.setdefault(key, len(labels))
            groups[history[i]].append(i)
        if k == 0:
            continue
        now = values[k::width]
        for members in groups.values():
            if len(members) < 2:
                continue
            total += _isotonic(members, start, now)
            matched += 1
            varying += int(start[members[0]] != start[members[-1]])
            # Max gap from a lower initial value, plus the range for a tie.
            previous = None
            batches = defaultdict(list)
            for i in members:
                batches[start[i]].append(i)
            for indices in batches.values():
                lo = min(indices, key=now.__getitem__)
                hi = max(indices, key=now.__getitem__)
                for kind, i in (("equal_start", hi), ("crossing", previous)):
                    if i is None:
                        continue
                    gap = now[i] - now[lo]
                    if gap > largest[kind]:
                        largest[kind] = gap
                        witnesses[kind] = {
                            "indices": [i, lo],
                            "sample": k,
                            "time": float(t[k]),
                            "initial": [float(y[j, 0]) for j in (i, lo)],
                            "observed": [float(y[j, k]) for j in (i, lo)],
                            "minimum_max_abs": _floor_float(Q(gap, 2 * scale)),
                        }
                if previous is None or now[hi] > now[previous]:
                    previous = hi
    mse = total / (n * (width - 1) * scale**2)
    return {
        "applicable": True,
        "matched_groups": matched,
        "groups_with_different_starts": varying,
        "minimum_mse": _floor_float(mse),
        "minimum_nmse": _floor_float(mse / variance) if variance else None,
        **witnesses,
    }
