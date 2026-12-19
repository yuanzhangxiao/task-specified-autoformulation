"""Partial identification of graph statements at indistinguishable inputs.

This is a sensitivity analysis conditional on the fitted forecast weights.
In each branch allow reassigning all uses of an external channel to any
same-role alias with exactly the same history in A and in B. A single
assignment applies jointly to every clause. The outside mass has no label.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np
from scipy.special import logsumexp

from . import bayes, causal_assess, projection
from .topology import Fact


def interchangeable(events: list[dict]) -> tuple[tuple[str, ...], ...]:
    """Inspect only supplied signals. Unit compatibility is a sensitivity assumption."""
    if not events or any("targets" in r for r in events):
        raise ValueError("Require outcome-free designs for training and assessment")
    groups = []
    for role in ("inputs", "auxiliaries", "covariates"):
        features = sorted(events[0][role])
        if any(sorted(r[role]) != features for r in events):
            raise ValueError("Roles differ across records")
        table = {}
        for signal in features:
            key = tuple(tuple(np.atleast_1d(e[role][signal]).tolist()) for e in events)
            table.setdefault(key, []).append(signal)
        groups.extend(tuple(g) for g in table.values() if len(g) > 1)
    return tuple(groups)


@dataclass(frozen=True)
class Ambiguity:
    lower: np.ndarray
    upper: np.ndarray
    nominal: np.ndarray
    complete: bool


def bounds(
    claim: bayes.Claim,
    supports: list[frozenset[Fact]],
    groups: tuple[tuple[str, ...], ...],
    *,
    budget: int = 4096,
) -> Ambiguity:
    """Optimize a predicate over branch-local alias assignments.

    A cap leaves unexamined possibilities open on both sides. Even when the
    labels of two requirements vary they need not vary independently.
    """
    if not supports or type(budget) is not int or budget < 0:
        raise ValueError("Need a roster and a nonnegative budget")
    lookup = {n: g for g in groups for n in g}
    if len(lookup) != sum(len(g) for g in groups):
        raise ValueError("Alias classes must be disjoint")
    lo, hi = [], []
    complete = True
    for support in supports:
        names = sorted({f.source for f in support if f.source in lookup})
        if not names:
            lo.append(claim.holds(support))
            hi.append(lo[-1])
            continue
        options = [lookup[n] for n in names]
        if prod(len(x) for x in options) > budget:
            lo.append(False)
            hi.append(True)
            complete = False
            continue
        outcomes = set()
        for assignment in product(*options):
            d = dict(zip(names, assignment, strict=True))
            changed = frozenset(
                Fact(d.get(f.source, f.source), f.target, f.kind) for f in support
            )
            outcomes.add(claim.holds(changed))
            if len(outcomes) == 2:
                break
        lo.append(all(outcomes))
        hi.append(any(outcomes))
    return Ambiguity(
        np.array(lo),
        np.array(hi),
        np.array([claim.holds(g) for g in supports]),
        complete,
    )


def reported(value: np.ndarray, reliability: float) -> np.ndarray:
    """One fresh, fallible binary assertion with symmetric reliability."""
    if (
        not 0.5 <= reliability < 1
        or not np.isfinite(value).all()
        or np.any((value < 0) | (value > 1))
    ):
        raise ValueError("Invalid reporting law")
    return reliability * value / (reliability * value + (1 - reliability) * (1 - value))


def posterior(
    named: np.ndarray, outside: np.ndarray, sensitivity: Ambiguity
) -> dict[str, np.ndarray]:
    """Sharp intervals given fixed predictive weights, including outside mass."""
    named = np.atleast_2d(named)
    outside = np.atleast_1d(outside)
    if (
        named.ndim != 2
        or outside.shape != (len(named),)
        or named.shape[1] != len(sensitivity.lower)
        or np.any(named < 0)
        or np.any(outside < 0)
        or not np.allclose(named.sum(axis=1) + outside, 1.0, rtol=0.0, atol=1e-9)
    ):
        raise ValueError("Need normalized posterior weights")
    lo = np.minimum(1.0, named @ sensitivity.lower)
    hi = np.minimum(1.0, np.maximum(lo, named @ sensitivity.upper + outside))
    return {
        "lower": lo,
        "upper": hi,
        "minimax_brier_forecast": (lo + hi) / 2,
        "worst_brier_regret": ((hi - lo) / 2) ** 2,
    }


def weights(law: projection.Mixture, y: np.ndarray, count: int):
    """A-fitted point predictions and a fixed spherical reserve, in SD units."""
    y = projection._rows(y, law.means.shape[1])
    if not 1 <= count <= len(law.means):
        raise ValueError("Invalid number of named branches")
    logs = np.empty((len(y), len(law.means)))
    for j, (mu, scale, lp) in enumerate(
        zip(law.means, law.sd, law.log_weights, strict=True)
    ):
        delta = (y - mu) / scale
        logs[:, j] = (
            lp - y.shape[1] * np.log(scale) - 0.5 * np.einsum("ij,ij->i", delta, delta)
        )
    if not np.isfinite(logs).all():
        raise ArithmeticError("Unresolved predictive density")
    p = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))
    within = np.exp(logs[:, :count] - logsumexp(logs[:, :count], axis=1, keepdims=True))
    return p[:, :count], p[:, count:].sum(axis=1), within


def report(
    c: dict, design: list[dict], issued: dict, law: projection.Mixture, y: np.ndarray
) -> dict:
    """Report independent diagnostics. Only one branch outcome vector may enter."""
    if y.ndim != 1:
        raise ValueError("Use a single assessment cohort")
    names = sorted(issued["members"])
    groups = interchangeable(design)
    supports = [
        frozenset(Fact(*f) for f in issued["members"][n]["support"]) for n in names
    ]
    named, outside, within = weights(law, y, len(names))
    result = {}
    for key, claim in causal_assess._statements(c).items():
        ambiguity = bounds(claim, supports, groups)
        interval = posterior(named, outside, ambiguity)
        nominal = ambiguity.nominal
        both = nominal.any() and not nominal.all()
        inside = law.log_weights[: len(names)]
        prior = np.exp(inside - logsumexp(inside))
        p = float(min(1.0, within[0] @ nominal)) if both else None
        previous = float(min(1.0, prior @ nominal)) if both else None
        # A log-odds difference computed from log probabilities avoids rounding
        # a near-certain label to exactly one before forming its odds.
        bf = None
        if both:
            delta = law.means[: len(names)] - y
            ln = inside - 0.5 * np.einsum("ij,ij->i", delta, delta)
            bf = float(
                (logsumexp(ln[nominal]) - logsumexp(ln[~nominal]))
                - (logsumexp(inside[nominal]) - logsumexp(inside[~nominal]))
            )
        result[key] = {
            "nominal_both_sides": bool(both),
            "prior_named": previous,
            "posterior_named": p,
            "log_bayes_factor_named": bf,
            "exact_assignment_search": ambiguity.complete,
            "alias_and_outside": {k: float(v[0]) for k, v in interval.items()},
        }
    return {
        "interpretation": (
            "Possible graph pathways. Conditional on frozen point predictions "
            "and the stated noise law."
        ),
        "assignment_scope": (
            "Same-role copies or substitutions within exact design aliases. "
            "Assumes compatible units."
        ),
        "alias_classes": groups,
        "posterior_outside": float(min(1.0, outside[0])),
        "statements": result,
    }
