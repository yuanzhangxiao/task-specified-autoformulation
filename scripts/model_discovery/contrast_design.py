"""Pick two sign-discriminating input contrasts without looking at sensor values.

The sign product eliminates the unknown orientation of a monotone sensor.
See docs/PHASE_C_DISCRIMINATING_MEASUREMENTS.md for the objective and limits.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import accumulate, pairwise

import numpy as np

from .comparisons import Pair


def intervals(base, refined, lengths) -> list[tuple]:
    """Return per-event lower and upper coordinates, and a common scale."""
    a, b = (np.asarray(x, dtype=float) for x in (base, refined))
    if (
        not lengths
        or any(int(n) != n or n < 1 for n in lengths)
        or a.shape != b.shape
        or a.shape != (sum(lengths),)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Expected aligned finite coordinates")
    with np.errstate(over="raise", invalid="raise"):
        padding = np.abs(a - b) + 128 * np.finfo(float).eps * np.max(np.abs([a, b]))
        low = np.nextafter(np.minimum(a, b) - padding, -np.inf)
        high = np.nextafter(np.maximum(a, b) + padding, np.inf)
        span = high.max() - low.min()
    edges = list(accumulate(lengths, initial=0))
    return [(low[i:j], high[i:j], span) for i, j in pairwise(edges)]


def gaps(x: list[tuple], p: Pair) -> np.ndarray:
    """Signed, minimum resolved difference divided by the global coordinate span."""
    ai, bi, scale = x[p.i]
    aj, bj, _ = x[p.j]
    if ai.shape != aj.shape:
        raise ValueError("Matched events need common samples")
    if scale <= 0:
        return np.zeros_like(ai)
    return (np.maximum(ai - bj, 0) - np.maximum(aj - bi, 0)) / scale


def design(left: list[tuple], right: list[tuple], pairs: list[Pair]) -> dict:
    """Use an ordered schedule. Earliest maximum in each class wins."""
    best = {}
    examined = 0
    counts = {"same": 0, "opposite": 0}
    for pair in pairs:
        if not 0 <= pair.i < pair.j < min(len(left), len(right)):
            raise ValueError("Invalid matched pair")
        u, v = gaps(left, pair), gaps(right, pair)
        if u.shape != v.shape:
            raise ValueError("Mismatched coordinates")
        score = np.minimum(np.abs(u), np.abs(v))
        examined += len(score)
        equal = np.signbit(u) == np.signbit(v)
        for k, mask in (("same", equal), ("opposite", ~equal)):
            keep = np.where(mask, score, 0.0)
            counts[k] += int(np.count_nonzero(keep))
            pos = int(np.argmax(keep))
            margin = float(keep[pos])
            if margin <= best.get(k, {}).get("margin", 0.0):
                continue
            best[k] = {
                "i": int(pair.i),
                "j": int(pair.j),
                "driver": pair.driver,
                "sample": pos,
                "margin": margin,
                "signs": [int(np.sign(t[pos])) for t in (u, v)],
                "signed_gaps": [float(t[pos]) for t in (u, v)],
            }
    rec = {"examined": examined, "resolved": counts}
    if len(best) != 2:
        return rec | {"status": "no_separation" if pairs else "no_matched_commands"}
    return rec | {
        "status": "designed",
        "comparisons": best,
        "guaranteed_score_under_bands": min(x["margin"] for x in best.values()),
        "predictions": [
            best["same"]["signs"][i] * best["opposite"]["signs"][i] for i in range(2)
        ],
    }


def evaluate(plan: dict, values: list[np.ndarray]) -> dict:
    """Test a fixed sign product and give its sharp robustness to reading errors."""
    if plan["status"] != "designed":
        return {"status": plan["status"]}
    if sorted(plan["predictions"]) != [-1, 1]:
        raise ValueError("Hypotheses are not separated")
    gaps = {}
    evidence = {}
    for label, record in plan["comparisons"].items():
        i, j, t = record["i"], record["j"], record["sample"]
        a, b = (float(values[k][t]) for k in (i, j))
        if not np.isfinite([a, b]).all():
            raise ValueError("Missing measurement")
        gaps[label] = Fraction(a) - Fraction(b)
        evidence[label] = [a, b]
    if not all(gaps.values()):
        return {"status": "tied_observations", "values": evidence}
    observed = 1 if gaps["same"] * gaps["opposite"] > 0 else -1
    radius = min(map(abs, gaps.values())) / 2
    return {
        "status": "conditional_sign_test",
        "observed": observed,
        "compatible_signs": plan["predictions"].index(observed),
        "contradicted_signs": plan["predictions"].index(-observed),
        "values": evidence,
        "radius": float(radius),
        "exact_strict_radius": str(radius),
    }
