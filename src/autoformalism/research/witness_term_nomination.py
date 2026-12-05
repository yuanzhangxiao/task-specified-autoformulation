"""Nominate single quadratic forcing terms from exact affine-superposition witnesses."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations_with_replacement, pairwise
from statistics import median

from autoformalism.research import construction_affine_family_consistency as affine
from autoformalism.research.scalar_family_screen import _samples
from scripts.audit_training_superposition import search

Polynomial = tuple[Fraction, Fraction, Fraction]


def _product(
    first: tuple[Fraction, ...], second: tuple[Fraction, ...]
) -> list[Polynomial]:
    """Represent a product of linear inputs on each normalized interval s in [0,1]."""
    result = []
    for (a, b), (c, d) in zip(pairwise(first), pairwise(second), strict=True):
        dx, dy = b - a, d - c
        result.append((a * c, a * dy + c * dx, dx * dy))
    return result


def _prefix(
    traces: dict[str, list[Polynomial]], witness: dict, times: dict[str, list]
) -> tuple[list[Fraction], dict]:
    """Return the weighted forcing polynomials for intervals ending by the witness."""
    weights = {key: Fraction(value) for key, value in witness["weights"].items()}
    time = times[next(iter(weights))]
    signature = []
    first = None
    active = 0
    for i in range(witness["index"]):
        coefficients = tuple(
            sum(w * traces[key][i][order] for key, w in weights.items())
            for order in range(3)
        )
        signature.extend(coefficients)
        if any(coefficients):
            active += 1
            if first is None:
                first = [time[i], time[i + 1]]
    return signature, {
        "first_active_interval": first,
        "active_intervals": active,
        "checked_intervals": witness["index"],
    }


def nominate_terms(fitting: list[dict], target: str, names: list[str]) -> dict:
    """Enumerate every one-coefficient square or product of supplied input levels.

    The caller establishes shared affine dynamics/initialization, exact observations
    and continuous piecewise-linear inputs. Only the strongest observed discrepancy
    returned by the bounded affine audit on each time grid is used. Passing means
    the feature breaks the forcing relation before its discrepancy time. Parameter
    fitting and whole-event forecasts must establish whether the response improves.
    """
    if not 1 <= len(names) <= 3 or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("Require one to three named supplied inputs")
    groups = search(fitting, target, names)
    witnesses = [g["witness"] for g in groups if g.get("witness")]
    incomplete = any("unresolved" in g for g in groups)
    names = sorted(names)
    samples = {r["id"]: {n: _samples(r["supplied"][n]) for n in names} for r in fitting}
    times = {r["id"]: r["time"] for r in fitting}
    centers = {n: float(median([row[n][0] for row in samples.values()])) for n in names}
    # Use exactly the common binary center that the forecast evaluator will receive.
    for row in samples.values():
        for name in names:
            c = Fraction.from_float(centers[name])
            row[name] = tuple(v - c for v in row[name])

    candidates = []
    signatures = []
    classes = {}
    for left, right in combinations_with_replacement(names, 2):
        traces = {key: _product(row[left], row[right]) for key, row in samples.items()}
        signature = []
        evidence = []
        for w in witnesses:
            prefix, detail = _prefix(traces, w, times)
            signature.extend(prefix)
            evidence.append(detail)
        basis = next((v for v in signature if v), None)
        representative = None
        if basis:
            normalized = tuple(v / basis for v in signature)
            representative = classes.setdefault(normalized, [left, right])
        signatures.append(signature)
        varying = sum(any(p[1] or p[2] for p in trace) for trace in traces.values())
        candidates.append(
            {
                "term": {
                    "inputs": [left, right],
                    "centers": [centers[left], centers[right]],
                },
                "nominated": bool(witnesses)
                and not incomplete
                and all(e["active_intervals"] for e in evidence),
                "fitting_events_with_varying_feature": varying,
                "evidence": evidence,
                "signature_class": representative,
            }
        )

    # A scalar coefficient can absorb a constant factor between two signatures.
    # The rank measures forcing information in these witnesses, across their
    # prefixes; it does not describe observability of the complete fitted system.
    rows = sorted(set(zip(*signatures, strict=True)))
    try:
        _, pivots = affine._rref([list(row) for row in rows], len(signatures))
        rank = len(pivots)
    except affine._Unsupported:
        rank = None

    eligible = sorted(
        (c for c in candidates if c["nominated"]),
        key=lambda c: (
            len(set(c["term"]["inputs"])),
            -c["fitting_events_with_varying_feature"],
            c["term"]["inputs"],
        ),
    )
    nominated = [c["term"] for c in eligible]
    if incomplete:
        reason = "affine_witness_search_unresolved"
    elif not witnesses:
        reason = "no_measured_affine_discrepancy"
    elif not nominated:
        reason = "no_single_product_breaks_every_registered_prefix_relation"
    else:
        reason = "single_product_breaks_every_registered_prefix_relation"
    return {
        "protocol": "witness-quadratic-nomination-1",
        "fitting_events": sorted(samples),
        "centers": centers,
        "witnesses": witnesses,
        "candidates": candidates,
        "witness_signature_rank": rank,
        "nominated": nominated,
        "selected": nominated[0] if nominated else None,
        "reason": reason,
    }
