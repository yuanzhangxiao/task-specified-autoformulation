"""Cover the closed triangle of shared decay multipliers without a rate cutoff."""

from __future__ import annotations

from fractions import Fraction

from autoformalism.research import fit_protection
from autoformalism.research.insulin_dose_bound import DoseBound
from autoformalism.research.insulin_rate_profile import Profile
from autoformalism.research.insulin_tail_bound import TailBound


def cover(tail, dose, *, depth=16, budget=20000):
    """Subdivide until each box has a witness, or explicitly leave a gap.

    Sorting the two multipliers loses no cases. With free coefficients the
    spaces for both tests are symmetric in the roots, even on the diagonal.
    """
    queue = [(0.0, 1.0, 0.0, 1.0, 0)]
    counts = {"meal": 0, "dose": 0}
    visited = deepest = 0
    while queue and visited < budget:
        x0, x1, y0, y1, n = queue.pop()
        if x0 > y1:
            continue
        visited += 1
        deepest = max(n, deepest)
        if tail.excludes(x0, x1, y0, y1):
            counts["meal"] += 1
        elif min(x0, y0) >= 0.875 and dose.excludes(x0, x1, y0, y1):
            counts["dose"] += 1
        else:
            if n >= depth:
                queue.append((x0, x1, y0, y1, n))
                break
            u = (x0 + x1) / 2
            v = (y0 + y1) / 2
            for a, b in ((x0, u), (u, x1)):
                for c, d in ((y0, v), (v, y1)):
                    queue.append((a, b, c, d, n + 1))
    return {
        "excluded": not queue,
        "visited": visited,
        "leaves": counts,
        "max_level": deepest,
        "unresolved_example": list(queue[-1]) if queue else None,
    }


def certify(study: Profile, reference: dict, *, wave_limit=0.501, tail_limit=660.0):
    """Use only with a Profile.from_training and its replayed original reference."""
    cap = (
        fit_protection.limits(reference)["events"]["train_003"]["I"]
        + fit_protection.ROUND_OFF
    )
    allowed = Fraction(cap) * 300 * Fraction(study.sd) ** 2
    if Fraction(tail_limit) ** 2 < allowed or wave_limit < 0.5:
        raise ValueError("Proof must relax both acceptance thresholds")
    observed = study.insulin[15] - study.insulin[3]
    if any(
        Fraction(x) - Fraction(y) != Fraction(z)
        for x, y, z in zip(study.insulin[15], study.insulin[3], observed, strict=True)
    ):
        raise ValueError("Inexact subtraction of insulin observations")
    # The official contrast window starts at the first nonzero dose sample.
    # Earlier differences are irrelevant and the prediction there is zero.
    observed[:30] = 0.0
    tail = TailBound(study.insulin[3, 10:], tail_limit)
    dose = DoseBound(observed, study.forcing[-1], wave_limit)
    return cover(tail, dose) | {
        "scope": "Continuous-time T2-hard 01 under the fixed training schedules",
        "meal_event": "train_003",
        "meal_tail_start": 10,
        "original_meal_nmse_cap": cap,
        "meal_tail_norm_limit": tail_limit,
        "dose_event": "train_015",
        "dose_start": 30,
        "relative_wave_limit": wave_limit,
    }
