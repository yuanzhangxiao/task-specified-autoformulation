"""Find the closest opposing predictions independently of any measured test response."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from scipy.special import ndtr, ndtri

from . import selection
from .generation import Hypothesis
from .grammar import Program
from .numerics import Fold, Prediction


def power_limit(distance: float, noise: float, alpha: float) -> float:
    """Simple-vs-simple Gaussian power, an upper bound for composite rivals."""
    if not (
        isfinite(distance)
        and distance >= 0
        and isfinite(noise)
        and noise > 0
        and 0 < alpha < 1
    ):
        raise ValueError("Invalid separation, measurement scale or risk")
    return float(ndtr(ndtri(alpha) + distance / noise))


def noise_limit(distance: float, alpha: float, power: float) -> float:
    """A necessary upper limit on standardized noise, conditional on this design."""
    if not (isfinite(distance) and distance >= 0 and 0 < alpha < power < 1):
        raise ValueError("Invalid separation, risk or power")
    return float(distance / (ndtri(power) - ndtri(alpha)))


@dataclass(frozen=True)
class Point:
    """One frozen mean and its scientific truth pattern within the specified grammar."""

    name: str
    fails: frozenset[str]
    mean: np.ndarray
    deletion: bool
    meta: dict


@dataclass(frozen=True)
class Design:
    """The first entry is the common compliant reference."""

    keys: tuple[str, ...]
    points: tuple[Point, ...]

    def __post_init__(self):
        if (
            not self.keys
            or len(set(self.keys)) != len(self.keys)
            or "entire" in self.keys
            or not self.points
            or len({p.name for p in self.points}) != len(self.points)
        ):
            raise ValueError("Need distinct claims and unique predictions")
        ref = self.points[0]
        if ref.fails or not ref.deletion or ref.mean.ndim != 1 or not ref.mean.size:
            raise ValueError("Need a compliant reference from the deletion arm")
        if any(not p.fails or not p.fails <= set(self.keys) for p in self.points[1:]):
            raise ValueError("Need violating alternatives")
        if any(
            p.mean.shape != ref.mean.shape or not np.isfinite(p.mean).all()
            for p in self.points
        ):
            raise ValueError("Incompatible predictive means")

    def closest(self, *, restricted: bool) -> dict[frozenset[str], Point]:
        """One representative per exact failure combination, labelled by the graph."""
        best: dict[frozenset[str], Point] = {}
        origin = self.points[0].mean

        def size(p: Point):
            return float(np.linalg.norm(p.mean - origin)), int(not p.deletion), p.name

        for p in self.points[1:]:
            if restricted and not p.deletion:
                continue
            if p.fails not in best or size(p) < size(best[p.fails]):
                best[p.fails] = p
        return best

    def retain(self) -> Design:
        """Retain a restricted representative even if the larger search improves it."""
        first = self.closest(restricted=True)
        both = list(first.values())
        for pattern, p in self.closest(restricted=False).items():
            if pattern not in first or not np.array_equal(p.mean, first[pattern].mean):
                both.append(p)
        return Design(self.keys, (self.points[0], *both))


def make_point(
    h: Hypothesis, a: selection.Fit, p: Prediction, f: Fold, reference: Prediction
) -> Point:
    """Subtract before scaling, making identical curves exact zero vectors."""
    diff = np.concatenate(
        [
            (
                (p.values[y][~f.fit, 1:] - reference.values[y][~f.fit, 1:])
                / f.scales[y]
            ).ravel()
            for y in f.starts
        ]
    )
    return Point(
        a.tag,
        h.fails,
        diff,
        h.base,
        {
            "settings": h.choice,
            "fit_error": a.error,
            "rates": list(p.rates),
            "rank": p.rank,
            "coefficients": p.coefficients,
            "warnings": a.warnings,
            "omitted_warnings": p.warnings(f, ~f.fit),
            "unidentified_linear_terms": p.rank < len(p.coefficients),
        },
    )


def roster(program: Program, f: Fold) -> Design:
    """Freeze predictions from the fitting half, then minimize their separation.

    Never use measured post-start targets of an omitted event. Only the shortest
    representative of each failure pattern and arm is needed in memory.
    """
    if program.task != f.task:
        raise ValueError("Wrong numerical task")
    by_key = {h.key: h for h in program.bank}
    trials = selection.solver(f)
    pool = {h.key: selection.fit(h, f, trials) for h in program.bank}
    winner = selection.best(
        [a for h in program.bank if h.base and not h.fails for a in pool[h.key]]
    )
    if winner is None:
        raise ValueError("No compliant reference in initial family")
    h0 = by_key[winner.key]
    base = selection.replay(winner, h0, trials, f)
    root = make_point(h0, winner, base, f, base)
    best = {}
    aliases = {"parallel", "supply"} if h0.choice.get("slow") == "serial" else set()
    for h in program.bank:
        if not h.fails:
            continue
        a = selection.best(pool[h.key])
        if a is None:
            raise ValueError("No parameter setting")
        choices = [a]
        if h.choice.get("slow") in aliases and h.choice == h0.choice | {
            "slow": h.choice["slow"]
        }:
            matched = pool[h.key][winner.index]
            if a.index != winner.index:
                choices.append(matched)
        for estimate in choices:
            p = selection.replay(estimate, h, trials, f)
            trial = make_point(h, estimate, p, f, base)
            opt = (float(np.linalg.norm(trial.mean)), trial.name)
            k = (trial.fails, h.base)
            if k not in best or opt < best[k][0]:
                best[k] = opt, trial
    return Design(
        tuple(r.key for r in program.requirements),
        (root, *(z for _, z in best.values())),
    ).retain()


def distances(d: Design, alpha: float, power: float) -> dict:
    """Provide thresholds both with and without conditioning on all other clauses."""
    n = d.points[0].mean.size
    result = {}
    for arm, flag in (("deletion", True), ("expanded", False)):
        per_pattern = d.closest(restricted=flag)
        distances_by_id = {
            p.name: float(np.linalg.norm(p.mean - d.points[0].mean))
            for p in per_pattern.values()
        }

        def nearest(points, distances_by_id=distances_by_id):
            if not points:
                return None
            gap = min(distances_by_id[p.name] for p in points)
            ties = sorted(p.name for p in points if distances_by_id[p.name] == gap)
            return {
                "distance": gap,
                "rms": gap / sqrt(n),
                "noise_limit": noise_limit(gap, alpha, power),
                "ties": ties,
            }

        by_requirement = defaultdict(dict)
        for key in d.keys:
            any_ = [p for k, p in per_pattern.items() if key in k]
            by_requirement[key]["any"] = nearest(any_)
            by_requirement[key]["alone"] = nearest(
                [p for p in any_ if len(p.fails) == 1]
            )
        by_requirement["entire"]["any"] = nearest(list(per_pattern.values()))
        result[arm] = dict(by_requirement)
    return result
