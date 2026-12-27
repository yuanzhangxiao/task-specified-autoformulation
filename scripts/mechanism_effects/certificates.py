"""Sufficient sign certificates for higher-order scalar lag kernels.

Every calculation here uses only the moments and the minimal scalar recurrence.
We never solve for or impose an orientation on individual hidden states.
"""

from __future__ import annotations

from fractions import Fraction as Q
from itertools import pairwise
from math import comb, gcd, lcm


def _filters(m, roots):
    """Successive derivatives minus a real pole. Each inverse is a positive filter."""
    values = list(m)
    for root in roots:
        yield values[0]
        values = [v - root * u for u, v in pairwise(values)]


def _positive_cascade(m, intervals):
    """Outward interval arithmetic on successive real factor coefficients."""
    bounds = [(v, v) for v in m]
    for low, high in intervals:
        if bounds[0][0] < 0:
            return False
        tmp = []
        for (a, b), (c, d) in pairwise(bounds):
            products = (a * low, a * high, b * low, b * high)
            tmp.append((c - max(products), d - min(products)))
        bounds = tmp
    return True


def _rational_times(m, roots):
    """Reduce distinct rational poles to a polynomial on the open unit interval."""
    if len(set(roots)) != len(roots):
        return None
    from sympy import Poly, Symbol

    den = lcm(*(r.denominator for r in roots))
    positions = [int((roots[-1] - r) * den) for r in roots]
    stride = gcd(*positions)
    if positions[0] // stride > 128:
        return None
    poly = [Q(0)] * (1 + positions[0] // stride)
    for root, pos in zip(roots, positions, strict=True):
        # Apply every other factor to isolate this exponential at time zero.
        other = [x for x in roots if x != root]
        coeff = list(_filters(m, [*other, root]))[-1]
        for r in other:
            coeff /= root - r
        poly[pos // stride] = coeff
    x = Symbol("s")
    p = Poly.from_list(poly[::-1], x, domain="QQ")
    # A zero at lag zero is the endpoint s=1. Zero is infinite lag.
    for endpoint in (0, 1):
        while p.eval(endpoint) == 0:
            p = p.exquo(Poly(x - endpoint, x, domain="QQ"))
    if any(k % 2 and v.count_roots(0, 1) for v, k in p.sqf_list()[1]):
        return "changes", "interior_odd_root"
    return "one_sided", "no_interior_odd_root"


def _real_certificates(m, q):
    """Isolate poles of the reduced polynomial using exact rational endpoints."""
    from sympy import Poly, Rational, Symbol

    poly = Poly.from_list(q[::-1], Symbol("s"), domain="QQ")
    roots = [
        (Q(a), Q(b))
        for (a, b), count in poly.intervals(eps=Rational(1, 2**48))
        for _ in range(count)
    ]
    if len(roots) == len(q) - 1:
        if _positive_cascade(m, roots):
            return "one_sided", "convolution_of_positive_filters"
        if all(a == b for a, b in roots):
            rates = [a for a, _ in roots]
            if list(_filters(m, rates))[-1] < 0:
                return "changes", "opposite_dominant_pole"
            return _rational_times(m, rates)
    elif len(roots) == 1 and len(q) == 4 and roots[0][0] == roots[0][1]:
        # k(t) = exp(a t) [A exp((r-a)t) + B cos(wt) + C sin(wt)].
        r = roots[0][0]
        a = (-q[-2] - r) / 2
        w2 = q[1] - 2 * a * r - a**2
        dc = (m[2] - 2 * a * m[1] + (a**2 + w2) * m[0]) / ((r - a) ** 2 + w2)
        amplitude2 = (m[0] - dc) ** 2 + (m[1] - a * m[0] - (r - a) * dc) ** 2 / w2
        if r < a or dc < 0 or (r == a and dc**2 < amplitude2):
            return "changes", "oscillation_or_dominant_signed_term"
        if dc**2 >= amplitude2:
            return "one_sided", "bounded_oscillatory_pair"
    return None


def _shift(p, value):
    return [
        sum(p[j] * comb(j, k) * value ** (j - k) for j in range(k, len(p)))
        for k in range(len(p))
    ]


def _hurwitz(p):
    """Strict Routh first column of a real monic polynomial, ascending powers."""
    n = len(p)
    a, b = (p[::-1][i::2] + [Q(0)] * n for i in (0, 1))
    for _ in range(n - 2):
        if b[0] <= 0:
            return False
        a, b = b, [x - a[0] * y / b[0] for x, y in zip(a[1:], b[1:], strict=False)]
    return b[0] > 0


def _discounted(m, q):
    """A negative weighted integral certifies a reversal, even at a late lag."""
    r = len(q) - 1
    # Polynomial part of Q(s) times the large-s expansion of the transfer.
    p = [sum(q[j] * m[j - k - 1] for j in range(k + 1, r + 1)) for k in range(r)]
    for d in [Q(0), *(Q(2) ** j for j in range(-5, 10))]:
        den = _shift(q, d)
        if not _hurwitz(den):
            continue
        # Coefficient of x^k in P(d-x)/Q(d-x) = integral t^k exp(-dt) k(t)/k!
        values = _shift(p, d)
        a = []
        for k in range(25):
            numerator = (-1) ** k * values[k] if k < len(values) else Q(0)
            w = sum((-1) ** j * den[j] * a[k - j] for j in range(1, min(r, k) + 1))
            a.append((numerator - w) / den[0])
            if a[-1] < 0:
                return "changes", f"negative_integral_after_orientation(d={d},k={k})"
    return None


def higher(m, q):
    """Decline rather than extrapolating the sign of a finite sample."""
    if max(x.numerator.bit_length() + x.denominator.bit_length() for x in q) > 512:
        return "unresolved", "large_recurrence"
    return (
        _real_certificates(m, q)
        or _discounted(m, q)
        or ("unresolved", "no_all_lag_certificate")
    )
