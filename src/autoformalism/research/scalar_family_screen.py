"""Exact support equivalence and training-only bounds for scalar forecast families.

Supports identify unrestricted, independently signed affine coefficients in the
levels, differences and optional signal-increment grammar. A fitted optimizer
with finite starts or bounds need not return the same fit for equivalent bases.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import pairwise
from math import comb, isfinite
from numbers import Integral, Real

from autoformalism.research.ordered_driver_certificate import _lower
from autoformalism.research.public_signal_equations import Term, _alias_key, _grammar


def enumerate_supports(
    target: str,
    names: Sequence[str],
    units: Mapping[str, str],
    *,
    allow_increments: bool,
    max_terms: int | None = None,
) -> tuple[list[tuple[Term, ...]], dict[str, int]]:
    """Return one independent basis per exact nonempty span, with raw counts.

    After each grammar column, retain the preferred basis and the number of
    independent bases for each attainable span. Extending equivalent spans by
    the same column produces the same span. A dependent subset cannot be a
    prefix of an independent basis. For the scalar grammar the incidence-graph
    component key encodes exact span equality independently of observed data.
    """
    if not target or any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError("Expected nonempty target and distinct supplied names")
    if target in names or not {target, *names} <= units.keys():
        raise ValueError("Expected separate named target and supplied units")
    if max_terms is not None and (type(max_terms) is not int or max_terms < 1):
        raise ValueError("max_terms must be a positive integer or None")
    terms = _grammar(target, sorted(names), units, allow_increments)
    cap = min(max_terms or len(terms), len(terms))
    # A record contains the number of independent bases, level count and basis
    # indices. Prefer fewer raw levels, then grammar order, as the scalar pilot did.
    empty = _alias_key(())
    spaces = {empty: (1, 0, ())}
    transitions = 0
    for i, term in enumerate(terms):
        previous = list(spaces.items())
        for key, (ways, levels, indices) in previous:
            if len(indices) == cap:
                continue
            transitions += 1
            extended = (*indices, i)
            new_key = _alias_key(tuple(terms[j] for j in extended))
            if new_key == key:
                continue
            preference = (levels + int(term.kind == "level"), extended)
            old_ways, old_levels, old_indices = spaces.get(new_key, (0, *preference))
            best = min(preference, (old_levels, old_indices))
            spaces[new_key] = (old_ways + ways, *best)
    del spaces[empty]
    bases = sorted((v[2] for v in spaces.values()), key=lambda b: (len(b), b))
    independent = sum(v[0] for v in spaces.values())
    raw = sum(comb(len(terms), k) for k in range(1, cap + 1))
    counts = {
        "terms_available": len(terms),
        "enumerated": raw,
        "rank_deficient": raw - independent,
        "equivalent_full_rank_supports": independent - len(bases),
        "unique_full_rank_spaces": len(bases),
        "transitions_checked": transitions,
    }
    return [tuple(terms[i] for i in basis) for basis in bases], counts


def _samples(values: Sequence[Real]) -> tuple[Fraction, ...]:
    """Preserve exact input integers and binary float values for proof comparisons."""
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Expected finite real-valued samples")
        if isinstance(value, Integral):
            result.append(Fraction(int(value)))
        elif isfinite(value):
            result.append(Fraction(*value.as_integer_ratio()))
        else:
            raise ValueError("Expected finite real-valued samples")
    return tuple(result)


def prefit_bound(rows: list[dict], target: str, sources: tuple[str, ...]) -> dict:
    """Bound worst absolute error and equal-event NMSE without fitting parameters.

    Inputs must be exact observed samples, with deterministic unique dynamics,
    the measured target initial, and complete piecewise-linear histories for
    every exogenous source of this scalar family. Any hidden coordinates must
    have shared initial values (or be determined by the matched information).
    Other initializers, stochasticity, interpolation or uncertain initial/input
    readings require their own certificate. Rows with different grids are never
    matched. No match yields a lower bound of zero, not a claim of a good fit.

    For each group with identical initial and input prefix, predictions at that
    sample must coincide. The group range divided by two bounds the largest
    absolute error. A group's squared error is minimized at its mean. Its scatter
    contributes to the equal-event mean MSE lower bound, divided by the pooled
    population variance of training targets. A zero variance leaves NMSE undefined.
    """
    if not rows or not target or target in sources or len(set(sources)) != len(sources):
        raise ValueError("Expected training events and distinct exogenous sources")
    grids = defaultdict(list)
    targets = {}
    inputs = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key.startswith("train_") or key in targets:
            raise ValueError("Expected distinct train_ event identifiers")
        if target in row["supplied"] or not set(sources) <= row["supplied"].keys():
            raise ValueError("Missing or ambiguous supplied source")
        time = _samples(row["time"])
        if len(time) < 2 or any(a >= b for a, b in pairwise(time)):
            raise ValueError("Expected at least two strictly increasing times")
        series = [_samples(row["supplied"][s]) for s in sources]
        y = _samples(row["targets"][target])
        if len(y) != len(time) or any(len(x) != len(time) for x in series):
            raise ValueError("Time, target and source samples must align")
        targets[key] = y
        inputs[key] = series
        grids[time].append(key)

    largest_gap = Fraction(0)
    witness = None
    weighted_scatter = Fraction(0)
    grid_pairs = matched_initial_pairs = 0
    for time, members in sorted(grids.items()):
        grid_pairs += comb(len(members), 2)
        # Prefix classes only split as more knots become available. Grouping
        # current values alone would incorrectly merge distinct past histories.
        classes = {key: targets[key][0] for key in sorted(members)}
        initial_counts = defaultdict(int)
        for initial in classes.values():
            initial_counts[initial] += 1
        matched_initial_pairs += sum(comb(n, 2) for n in initial_counts.values())
        for i, t in enumerate(time):
            groups = defaultdict(list)
            for key, prefix in classes.items():
                current = tuple(x[i] for x in inputs[key])
                groups[prefix, current].append(key)
            for label, group in enumerate(groups.values()):
                for key in group:
                    classes[key] = label
                if len(group) < 2:
                    continue
                levels = [(targets[key][i], key) for key in group]
                low, left = min(levels)
                high, right = max(levels)
                if high == low:
                    continue
                gap = high - low
                if gap > largest_gap:
                    largest_gap = gap
                    witness = {
                        "left_event": left,
                        "right_event": right,
                        "time": float(t),
                        "gap": _lower(gap),
                    }
                mean = sum(y for y, _ in levels) / len(levels)
                weighted_scatter += sum((y - mean) ** 2 for y, _ in levels) / len(time)
    samples = [y for series in targets.values() for y in series]
    overall_mean = sum(samples) / len(samples)
    variance = sum((y - overall_mean) ** 2 for y in samples) / len(samples)
    return {
        "status": "positive_lower_bound" if largest_gap else "no_positive_bound_found",
        "lower_bound": _lower(largest_gap / 2),
        "mean_event_nmse_lower_bound": (
            _lower(weighted_scatter / (len(rows) * variance)) if variance else None
        ),
        "witness": witness,
        "comparable_grid_pairs": grid_pairs,
        "matched_initial_pairs": matched_initial_pairs,
        "excluded_cross_grid_pairs": comb(len(rows), 2) - grid_pairs,
    }
