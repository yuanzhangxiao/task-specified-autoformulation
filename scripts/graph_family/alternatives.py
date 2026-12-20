"""Choose an alternative edit using event reweighting at the complete training fit."""

from __future__ import annotations

from math import fsum

import numpy as np

from . import edits, flow, ranking


def _differences(r, a, columns, lo, hi, keys, anchor):
    """Bound the reduction relative to anchor, solving only competitive boxes."""
    local = ranking.shortlist(r, a, columns, lo, hi, keys, keep=1)
    fits = local["fits"]
    lower = local["lower"]

    def fill(unknown: list[str]):
        if unknown:
            ids = [index[k] for k in unknown]
            result = ranking.shortlist(
                r, a, columns[:, ids], lo, hi, tuple(unknown), keep=len(unknown)
            )
            fits.update(result["fits"])
            lower.update(result["lower"])

    index = {k: i for i, k in enumerate(keys)}
    if anchor not in fits:
        fill([anchor])
    cost = fits[anchor]["loss"]
    fill([k for k in keys if k not in fits and lower[k] < cost])
    changes = {}
    for k in keys:
        if k == anchor or k not in fits:
            changes[k] = (0.0, 0.0, 0.0)
        else:
            loss = fits[k]["loss"]
            changes[k] = (
                max(0.0, lower[anchor] - loss),
                max(0.0, cost - loss),
                max(0.0, cost - lower[k]),
            )
    return changes, len(fits)


def pair(
    residual: np.ndarray,
    previous: np.ndarray,
    extra: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    keys: tuple[str, ...],
    lengths: list[int],
) -> dict:
    """Keep the full-data winner and cover changes in event importance.

    Rows already have equal weights per event, then per knot in that event.
    Dropping a block changes only the quadratic approximation. There is no
    use of an omitted outcome as a forecast score.
    """
    if (
        len(keys) < 2
        or not lengths
        or any(type(n) is not int or n <= 0 for n in lengths)
        or sum(lengths) != len(residual)
    ):
        raise ValueError(
            "Need two distinct proposals and complete positive event sizes"
        )
    base = ranking.shortlist(residual, previous, extra, lo, hi, keys, keep=2)
    first, second = base["chosen"]
    n = len(lengths)
    evidence = []
    solves = []
    if n > 1:
        multiplier = np.sqrt(n / (n - 1))
        start = 0
        for length in lengths:
            mask = np.ones(len(residual), dtype=bool)
            mask[start : start + length] = False
            start += length
            deltas, count = _differences(
                residual[mask] * multiplier,
                previous[mask] * multiplier,
                extra[mask] * multiplier,
                lo,
                hi,
                keys,
                first,
            )
            evidence.append(deltas)
            solves.append(count)
    scores = {
        k: [fsum(entry[k][i] for entry in evidence) / n for i in range(3)]
        for k in keys
        if k != first
    }
    challenger = min(scores, key=lambda k: (-scores[k][1], k))
    if scores[challenger][1] <= base["epsilon"]:
        challenger = second
    ceiling = max(value[2] for value in scores.values())
    gap = max(0.0, ceiling - scores[challenger][0])
    return {
        "chosen": [first, challenger],
        "ordinary": [first, second],
        "full_gap": base["local_gap"][0],
        "conditional_gap": gap,
        "conditional_gain": scores[challenger][1],
        "by_position": [entry[challenger][1] for entry in evidence],
        "scores": scores,
        "screened": base["screened"],
        "solved": base["solved"],
        "extra_screened": len(evidence) * len(keys),
        "extra_solved": sum(solves),
    }


def choose(grid: flow.Inputs, y, p, terms, live, menu):
    """Use the same scales and constraints as the ordinary two-term shortlist."""
    low, high = edits.bounds(terms)
    block = flow.linearize(grid, terms, p, menu)
    scale = (high - low)[live] / 8
    return pair(
        grid.w * (block[:, 0] - y),
        block[:, 1 : 1 + len(p)][:, live] * scale * grid.w[:, None],
        block[:, 1 + len(p) :] * grid.w[:, None],
        np.maximum(-1.0, (low - p)[live] / scale),
        np.minimum(1.0, (high - p)[live] / scale),
        menu,
        grid.lengths,
    )
