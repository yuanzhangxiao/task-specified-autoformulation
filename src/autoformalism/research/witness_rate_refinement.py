"""Nominate a bounded local rate grid from fixed-rate training certificates."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import exp, isfinite, log


def _local_axis(center: float, old: set[float]) -> set[float]:
    """Take at most seven local samples, staying within the inherited range."""
    if center == 0:
        # Zero has no multiplicative scale. Use its nearest neighbor on each
        # available side for an additive subdivision instead.
        sides = (
            max((v for v in old if v < 0), default=0),
            min((v for v in old if v > 0), default=0),
        )
        return {0.0, *(side * t for side in sides for t in (0.25, 0.5, 1.0))}
    lo, hi = min(old), max(old)
    return {min(hi, max(lo, center * 2 ** (i / 4))) for i in (-4, -2, -1, 0, 1, 2, 4)}


def nominate_grid(rows: list[dict]) -> dict | None:
    """Refine the largest *quantified* positive ceiling among supplied features.

    Ties use the archived term and rate indices. Unresolved proofs cannot rank
    or exclude a region. Previously tested points retain their exact values.
    """
    seen = set()
    identities = {}
    quantified = []
    for row in rows:
        term_index, rate_index = row["term_index"], row["rate_index"]
        term, rates = tuple(row["term"]), tuple(row["rates"])
        if (
            len(rates) != 2
            or not all(isfinite(x) for x in rates)
            or rates[1] <= 0
            or not term
            or (term_index, rate_index) in seen
        ):
            raise ValueError(
                "Expected distinct indexed cells with finite rates and positive decay"
            )
        seen.add((term_index, rate_index))
        for key, value in ((("term", term_index), term), (("rate", rate_index), rates)):
            if identities.setdefault(key, value) != value:
                raise ValueError("Inconsistent archived feature or rate identity")
        proof = row["result"]
        if proof["status"] == "certified_upper":
            upper = proof["upper_fraction"]
            if not isfinite(upper):
                raise ValueError("Expected a finite certified fraction")
            if upper > 0:
                quantified.append((-upper, term_index, rate_index, row))
        elif proof["status"] not in ("certified_infeasible", "unresolved"):
            raise ValueError("Unknown certificate status")
    if not quantified:
        return None
    negative_upper, term_index, rate_index, anchor = min(quantified)
    prior = {
        tuple(r["rates"]): r["rate_index"]
        for r in rows
        if r["term_index"] == term_index
    }
    feedback, decay = anchor["rates"]
    fs = sorted(_local_axis(feedback, {f for f, _ in prior}))
    ds = _local_axis(decay, {d for _, d in prior})
    next_decay = min((d for f, d in prior if f == feedback and d > decay), default=None)
    if next_decay is not None:
        ds.update(
            exp((1 - t) * log(decay) + t * log(next_decay)) for t in (0.25, 0.5, 0.75)
        )
    pairs = list(product(fs, sorted(ds)))
    return {
        "term_index": term_index,
        "term": list(anchor["term"]),
        "anchor_index": rate_index,
        "anchor_rates": [feedback, decay],
        "prior_upper_fraction": -negative_upper,
        "feedback_values": fs,
        "decay_values": sorted(ds),
        "bridge_to_decay": next_decay,
        "pairs": [list(pair) for pair in pairs],
        "old_pair_indices": {
            str(i): prior[pair] for i, pair in enumerate(pairs) if pair in prior
        },
    }


def skip_fit(proof: dict, fraction: float) -> str | None:
    """Exclude only demands ruled out by an authenticated fixed-rate certificate.

    At zero the fitter drops all signed-extremum constraints. A negative upper
    bound therefore excludes only positive demands. Infeasibility of the free
    fraction problem also excludes the zero-demand fit.
    """
    if not isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Expected a finite requested fraction in [0, 1]")
    status = proof["status"]
    if status == "certified_infeasible":
        return status
    if status == "certified_upper":
        upper = proof["upper_fraction"]
        if not isfinite(upper):
            raise ValueError("Expected a finite upper bound")
        if fraction > 0 and Fraction(fraction) > Fraction(upper):
            return status
    elif status != "unresolved":
        raise ValueError("Unknown certificate status")
    return None
