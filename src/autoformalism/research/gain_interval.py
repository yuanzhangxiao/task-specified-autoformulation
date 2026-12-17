"""Necessary conditions for an affine adjustment to preserve training events."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import isqrt

import numpy as np

# None means empty, () means the whole real line. Only bounded intervals
# occur otherwise, because both sides of every observation are protected.
_Interval = tuple[Fraction, Fraction] | tuple[()] | None
_Pair = tuple[float, np.ndarray, float]
_Feature = tuple[list[Fraction], Fraction]
_GUARD = Fraction(1, 10**10)


def _intersect(*intervals: _Interval) -> _Interval:
    if None in intervals:
        return None
    bounded = [x for x in intervals if x]
    if not bounded:
        return ()
    lo, hi = max(x[0] for x in bounded), min(x[1] for x in bounded)
    return (lo, hi) if lo <= hi else None


def _display(interval: _Interval) -> list[float | None] | None:
    if interval is None:
        return None
    return [float(x) for x in interval] if interval else [None, None]


def _decision(interval: _Interval, reason: str, conflict: bool = False) -> dict:
    excluded = interval is None or conflict
    return {
        "status": "excluded" if excluded else "open",
        "excluded": excluded,
        "interval": _display(interval),
        "reason": reason,
    }


def _radius(square: Fraction) -> Fraction:
    """Enclose the square root from above without narrowing an interval."""
    if not square:
        return Fraction()
    a, b = square.as_integer_ratio()
    shift = max(0, 80 + (b.bit_length() - a.bit_length()) // 2)
    return Fraction(isqrt((a << (2 * shift)) // b) + 1, 1 << shift)


def _pair(
    ratio: float, slopes: np.ndarray, tol: float, k: int
) -> tuple[_Interval, dict, _Feature]:
    """A nonzero nuisance slope can compensate any gain in this pair alone."""
    if slopes.shape != (k,) or tol < 0:
        raise ValueError("Invalid contrast")
    d, *h = map(Fraction, slopes.tolist())
    c = Fraction(ratio) - 1
    limit = Fraction(tol) + _GUARD * max(1, abs(c))
    if any(h):
        result, reason = (), "nuisance_can_offset_gain"
    elif d:
        mid, span = -c / d, limit / abs(d)
        result, reason = (mid - span, mid + span), "contrast_interval"
    else:
        result, reason = (() if abs(c) <= limit else None), "fixed_contrast"
    info = _decision(result, reason) | {"nominal_ratio": ratio, "tolerance": tol}
    return result, info, ([*h, d, c], limit)


def _event(
    b: np.ndarray,
    x: np.ndarray,
    cap: float,
    features: list[_Feature],
    pair_range: _Interval,
) -> tuple[_Interval, dict]:
    """Complete squares in nuisance coordinates, then the gain coordinate.

    Exact elimination on supplied binary64 samples preserves rank even for
    tiny directions. The final column represents the fixed constant one.
    Transform the contrast rows by the same changes of coordinates.
    """
    k = x.shape[1]
    data = np.column_stack((x[:, 1:], x[:, 0], b))
    design = np.array([list(map(Fraction, row)) for row in data.tolist()])
    gram = design.T @ design / len(b)
    rows = np.vstack([gram, *(v for v, _ in features)])
    weights = []
    for i in range(k):
        weight = rows[i, i]
        weights.append(weight)
        if weight:
            rows[i + 1 :, i + 1 :] -= np.outer(
                rows[i + 1 :, i], rows[i, i + 1 :] / weight
            )
    floor = rows[k, k]
    q = weights[-1]
    center = -rows[k - 1, k] / q if q else Fraction()
    limit = Fraction(cap) + _GUARD * max(1, Fraction(cap))
    if floor > limit:
        interval = None
    elif q:
        span = _radius((limit - floor) / q)
        interval = (center - span, center + span)
    else:
        interval = ()

    # In diagonal coordinates the cost above the floor is sum(w_i * u_i^2).
    # Reaching a contrast band with gap g and slopes v costs at least
    # g^2 / sum(v_i^2 / w_i) by Cauchy-Schwarz. A free direction costs zero.
    lower = floor
    if pair_range:
        lo, hi = pair_range
        lower += q * max(lo - center, center - hi, 0) ** 2
    for row, (_, tolerance) in zip(rows[k + 1 :], features, strict=True):
        gap = abs(row[k]) - tolerance
        if gap <= 0 or any(v and not w for v, w in zip(row[:k], weights, strict=True)):
            continue
        dual = sum(v * v / w for v, w in zip(row[:k], weights, strict=True) if w)
        if dual:
            lower = max(lower, floor + gap * gap / dual)
    reason = "event_interval"
    if interval is None:
        reason = "event_floor_above_cap"
    elif lower > limit:
        reason = "contrast_forces_event_above_cap"
    info = _decision(interval, reason, lower > limit) | {
        "cap": cap,
        "minimum_mse": float(floor),
        "minimum_mse_given_pairs": float(lower) if pair_range is not None else None,
    }
    return interval, info


def assess(
    base: Sequence[np.ndarray],
    columns: Sequence[np.ndarray],
    caps: np.ndarray,
    pairs: Sequence[_Pair],
) -> dict:
    """Test MSE(b + Xp) <= cap and |ratio + slopes @ p - 1| <= tolerance.

    Event rows are normalized errors and slopes, excluding initialization.
    All intervals are offsets in p[0] from the supplied nominal prediction.
    Each event gets independent unrestricted nuisance offsets p[1:]. Its
    conditional minimum is a lower bound when multiple contrasts involve
    nuisance coordinates. Open means unresolved, never proven feasible.
    """
    try:
        caps = np.asarray(caps, dtype=float)
        if caps.shape != (len(base),) or not len(base) or np.any(caps < 0):
            raise ValueError("Invalid event caps")
        k = np.asarray(columns[0]).shape[1]
        ranges, contrasts, features = [], [], []
        for ratio, slopes, tol in pairs:
            r, info, feature = _pair(
                float(ratio), np.asarray(slopes, dtype=float), float(tol), k
            )
            ranges.append(r)
            contrasts.append(info)
            features.append(feature)
        pair_range = _intersect(*ranges)
        events = []
        for residual, slopes, cap in zip(base, columns, caps, strict=True):
            b, x = np.asarray(residual, dtype=float), np.asarray(slopes, dtype=float)
            if b.ndim != 1 or not b.size or not k or x.shape != (b.size, k):
                raise ValueError("Invalid event design")
            r, info = _event(b, x, float(cap), features, pair_range)
            ranges.append(r)
            events.append(info)
        common = _intersect(*ranges)
        reason = "open_relaxation" if common is not None else "disjoint_gain_intervals"
        if pair_range is None:
            reason = "incompatible_contrasts"
        elif any(e["excluded"] for e in events):
            common, reason = None, "event_cap_conflict"
        return _decision(common, reason) | {
            "pair_interval": _display(pair_range),
            "events": events,
            "pairs": contrasts,
        }
    except (IndexError, TypeError, ValueError, ArithmeticError):
        return {
            "excluded": False,
            "status": "abstain",
            "reason": "invalid_or_unrepresentable_design",
            "interval": None,
            "pair_interval": None,
            "events": [],
            "pairs": [],
        }
