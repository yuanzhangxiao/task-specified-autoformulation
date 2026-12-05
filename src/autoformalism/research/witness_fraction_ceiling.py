"""Bound the continuous reversal fraction allowed by a whole fitting contrast."""

from __future__ import annotations

from fractions import Fraction
from math import isqrt

from autoformalism.research.affine_direction_certificate import _outward
from autoformalism.research.scalar_family_screen import _samples


def _sqrt_upper(q: Fraction) -> Fraction:
    """Bound a rational square root from above at 64 significant binary bits."""
    if not q:
        return Fraction(0)
    shift = 64 - (q.numerator.bit_length() - q.denominator.bit_length()) // 2
    unit = Fraction(2) ** -shift
    scaled = q / unit**2
    k = isqrt(scaled.numerator // scaled.denominator)
    return (k + int(Fraction(k * k) < scaled)) * unit


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), Fraction(0))


def _coordinates(x, y, idx):
    """Project the response and the two signed fraction functionals on the design."""
    cols = [list(z) for z in zip(*x, strict=True)]
    cols = [z for z in cols if any(z)]
    norms = [_dot(z, z) for z in cols]
    if len(cols) == 2:
        cross = _dot(*cols)
        det = norms[0] * norms[1] - cross**2
        if not det:
            cols.pop()
            norms.pop()
    if len(cols) == 2:
        inv = [[norms[1] / det, -cross / det], [-cross / det, norms[0] / det]]
    elif cols:
        inv = [[1 / norms[0]]]
    else:
        inv = []
    f = [_dot(z, y) for z in cols]
    center = [_dot(row, f) for row in inv]
    sse = _dot(y, y) - _dot(center, f)
    levels = [[z[i] / y[i] for z in cols] for i in idx]
    means = [_dot(row, center) for row in levels]
    cov = [[_dot(a, [_dot(r, b) for r in inv]) for b in levels] for a in levels]
    return sse, means, cov, len(cols)


def _derivative_sign(dm, var, gradient, curvature):
    """Sign of dm + gradient/sqrt(var), including the subgradient at a cusp."""
    if var == 0:
        return 0 if dm**2 <= curvature else (1 if dm > 0 else -1)
    a = (dm > 0) - (dm < 0)
    b = (gradient > 0) - (gradient < 0)
    if a == b or b == 0:
        return a
    if not a:
        return b
    diff = dm**2 * var - gradient**2
    return a * ((diff > 0) - (diff < 0))


def fraction_ceiling(X, y, extrema, nmse_budget_sse, *, relative_slack=1e-8):
    """Continuous upper bound at one fixed rate on the registered fitting grid.

    X contains one or two numerical unit response columns and y the weighted
    measured trajectory. The caller supplies the full-contrast SSE allowance.
    For n equally weighted knots in N fitting events, that allowance is
    NMSE_limit * N * n * training_variance * sum(w_i**2). Use a rational or
    conservatively enlarged allowance. All calculations after ingesting the
    tabulated responses and allowance use exact rational arithmetic.
    """
    x = [_samples(row) for row in X]
    y = _samples(y)
    if (
        not y
        or len(x) != len(y)
        or len(x[0]) not in (1, 2)
        or any(len(z) != len(x[0]) for z in x)
    ):
        raise ValueError("Require aligned one- or two-column contrast responses")
    budget, slack = Fraction(nmse_budget_sse), Fraction(relative_slack)
    if budget < 0 or not 0 <= slack < 1:
        raise ValueError(
            "Require nonnegative SSE allowance and relative slack in [0,1)"
        )
    lo, hi = extrema
    if not (
        0 <= lo < len(y) and 0 <= hi < len(y) and y[lo] == min(y) and y[hi] == max(y)
    ):
        raise ValueError("Extrema must be measured on the fitting contrast")
    info = {
        "upper_fraction": None,
        "extrema": [int(lo), int(hi)],
        "contrast_sse_allowance": _outward(budget, upper=True),
        "constraint_relaxation": float(slack),
        "scope": (
            "Shared gains at the fixed tabulated rates. Uses the fitting contrast, "
            "relaxing all other constraints."
        ),
    }
    if not y[lo] < 0 < y[hi]:
        return info | {"status": "no_observed_reversal"}
    minimum, means, cov, rank = _coordinates(x, y, (lo, hi))
    info.update(contrast_minimum_sse=_outward(minimum, upper=False), design_rank=rank)
    radius = budget - minimum
    if radius < 0:
        return info | {"status": "contrast_exceeds_nmse_for_every_fraction"}
    dm = means[0] - means[1]
    linear = radius * (cov[0][1] - cov[1][1])
    quadratic = radius * (cov[0][0] + cov[1][1] - 2 * cov[0][1])
    offset = radius * cov[1][1]

    def variance(t):
        return offset + t * (2 * linear + quadratic * t)

    # Minimize the ellipsoid support of a convex mixture of the two observed
    # fractions. Exact derivative signs bracket the minimizer on [0,1].
    low, high = Fraction(0), Fraction(1)
    for _ in range(52):
        t = (low + high) / 2
        sign = _derivative_sign(dm, variance(t), linear + quadratic * t, quadratic)
        if sign == 0:
            low = high = t
            break
        if sign > 0:
            high = t
        else:
            low = t

    def upper(t):
        return means[1] + t * dm + _sqrt_upper(variance(t))

    t = min((low, high), key=upper)
    ceiling = upper(t) / (1 - slack)
    # The tighter quantity is the best fraction on this relaxed ellipsoid. The
    # interval includes the bisection and square-root roundoff, even for rank one.
    variance_at_t = variance(t)
    sqrt_hi = _sqrt_upper(variance_at_t)
    sqrt_lo = variance_at_t / sqrt_hi if sqrt_hi else 0
    max_slope = abs(dm) + _sqrt_upper(quadratic)
    lower = (means[1] + t * dm + sqrt_lo - max_slope * (high - low)) / (1 - slack)
    return info | {
        "status": "certified_upper",
        "mixing_weight": str(t),
        "upper_fraction": _outward(ceiling, upper=True),
        "relaxed_optimum_lower": _outward(lower, upper=False),
    }
