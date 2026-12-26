"""Post hoc training-loss bounds for exact input histories.

This audit never changes a fitted model, the selection policy or a prediction.
Operate on noiseless, aligned events with known measured starts. Use a
relaxation of the continuous ODE and exact arithmetic on stored observations.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

from scripts.feedback_paths.graph import Model, paths
from scripts.feedback_paths.public import Brief

from . import bounds


def residual(ties: Iterable[Sequence[int]], lower: int | None = None) -> Fraction:
    """Squared distance to ordered levels with ties and an optional fixed floor.

    Each group has one fitted value. Merge adjacent groups with descending
    means. The means are weighted by group size. Clip from below only after
    forming the ordered blocks. All arguments use the same integer units.
    """
    blocks = []
    squares = 0
    for group in ties:
        if not group:
            raise ValueError("Empty tie")
        total, n = sum(group), len(group)
        squares += sum(v * v for v in group)
        while blocks and blocks[-1][0] * n > total * blocks[-1][1]:
            a, b = blocks.pop()
            total, n = total + a, n + b
        blocks.append((total, n))
    score = Fraction(squares)
    for total, n in blocks:
        if lower is not None and total < n * lower:
            score += lower * (n * lower - 2 * total)
        else:
            score -= Fraction(total * total, n)
    return score


def integer_scale(values: list[list[float]]) -> tuple[int, list[list[int]]]:
    """Binary floating point observations share a power-of-two denominator."""
    ratios = [[float(y).as_integer_ratio() for y in row] for row in values]
    scale = max(d for event in ratios for _, d in event)
    return scale, [[n * (scale // d) for n, d in event] for event in ratios]


def partitions(rows: list[dict], target: str):
    """Group by the other measured starts and complete forcing prefixes.

    A linear interpolator needs both endpoints of each past interval.
    Refinement at each knot prevents trajectories from rejoining after
    their input paths have differed, even if later values coincide.
    """
    clock = rows[0]["time"]
    if (
        len(clock) < 2
        or any(r["time"] != clock for r in rows)
        or any(a >= b for a, b in pairwise(clock))
    ):
        raise ValueError("Require aligned, increasing clocks")
    labels = [
        (
            tuple(sorted((k, v[0]) for k, v in r["targets"].items() if k != target)),
            tuple(sorted(r["covariates"].items())),
        )
        for r in rows
    ]
    for i in range(len(clock)):
        groups = defaultdict(list)
        for j, r in enumerate(rows):
            command = tuple(
                (field, k, v[i])
                for field in ("inputs", "auxiliaries")
                for k, v in sorted(r[field].items())
            )
            groups[labels[j], command].append(j)
        for label, members in enumerate(groups.values()):
            for j in members:
                labels[j] = label
            if i and len(members) > 1:
                yield i, members


@dataclass(frozen=True)
class Floor:
    """All quantities are contributions to equally weighted whole-model loss."""

    rising: Fraction
    falling: Fraction
    ordered: Fraction
    identical: Fraction


def target_floor(rows: list[dict], name: str, sd: float, n_targets: int) -> Floor:
    """Sum disjoint knotwise projections and normalize by the stored scale."""
    if not rows or not 0 < sd < math.inf or n_targets < 1:
        raise ValueError("Empty observations or undefined normalization")
    scale, y = integer_scale([r["targets"][name] for r in rows])
    steps = len(rows[0]["time"]) - 1
    if steps < 1 or any(len(v) != steps + 1 for v in y):
        raise ValueError("Unaligned target")
    norm = (Fraction(float(sd)) * scale) ** 2 * len(y) * steps * n_targets
    ordered = identical = Fraction()
    for k, members in partitions(rows, name):
        ties = defaultdict(list)
        for j in members:
            ties[y[j][0]].append(y[j][k])
        ordered += residual(ties[v] for v in sorted(ties))
        identical += sum(
            residual([points]) for points in ties.values() if len(points) > 1
        )

    def direction(sign):
        return (
            sum(
                residual(((sign * value,) for value in event[1:]), sign * event[0])
                for event in y
            )
            / norm
        )

    return Floor(direction(1), direction(-1), ordered / norm, identical / norm)


def limits(
    brief: Brief, rows: list[dict], sd: dict, *, clean: bool
) -> dict[str, Floor]:
    """Reject configurations for which this diagnostic does not have its premises."""
    if clean is not True or brief.task.initialization != "common_hidden_preparation":
        raise ValueError("Require clean data and common hidden preparation")
    return {
        t: target_floor(rows, brief.keys[t], sd[brief.keys[t]], len(brief.y))
        for t in brief.y
    }


def lower_bound(
    model: Model, obs: bounds.Observations, costs: dict[str, Floor]
) -> Fraction:
    """Use one bound per output, avoiding double counting the same residual."""
    if not obs.clean or costs.keys() != {y for y, _ in obs.floors}:
        raise ValueError("Different target set or unreliable observations")
    checks = bounds.screen(model, obs)
    score = Fraction()
    for y, floor in costs.items():
        feedback = any(len(p) > 2 for p in paths(model.edges, y, y))
        across = floor.identical if feedback else floor.ordered
        direction = checks["monotone"].get(y, {}).get("direction")
        within = {"+": floor.rising, "-": floor.falling, None: Fraction()}[direction]
        score += max(within, across)
    return score
