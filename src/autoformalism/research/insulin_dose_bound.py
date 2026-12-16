"""An exact enclosure for two shared decay rates in a matched insulin contrast.

For zero initial difference, the two-state linear cascade responds in the
span of two exponential convolutions. At coincident rates the second column
is a derivative. Nonnegative driver samples define a piecewise linear input
on a unit grid. The caller verifies these assumptions against the graph.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from math import gcd, isfinite, isqrt
from operator import add, mul, sub

_SCALE = 1 << 48
Row = tuple[int, ...]


def _vector(values: Iterable[float | Fraction]) -> Row:
    """Preserve binary64 samples or exact differences of binary64 samples."""
    v = tuple(x if isinstance(x, Fraction) else float(x) for x in values)
    if not all(isinstance(x, Fraction) or isfinite(x) for x in v) or not any(v):
        raise ValueError("Expected a finite nonzero vector")
    pairs = [x.as_integer_ratio() for x in v]
    den = max(d for _, d in pairs)
    if any(den % d for _, d in pairs):
        raise ValueError("Expected binary rational samples")
    row = [n * (den // d) for n, d in pairs]
    common = gcd(*row)
    return tuple(x // common for x in row)


def _round(x: float, upper: bool) -> int:
    """Round a pole endpoint outward in units of 2**-48."""
    n, d = float(x).as_integer_ratio()
    return (n * _SCALE + (d - 1 if upper else 0)) // d


def _coefficients(x: int, y: int, upper: bool) -> tuple[int, int]:
    """Enclose c(x) and the negative divided difference -c[x,y].

    For A=1-x and B=1-y the series are sum A^j/(j+2) and
    sum (A^j + A^(j-1)*B + ... + B^j)/(j+3). At A,B <= 1/8,
    each tail from j=18 is < (1/8)^18/(1-1/8) < one grid unit.
    """
    a, b = _SCALE - x, _SCALE - y
    shift = _SCALE - 1 if upper else 0
    c = h = int(upper)
    power = divided = _SCALE
    for j in range(18):
        c += (power + (j + 1 if upper else 0)) // (j + 2)
        h += (divided + (j + 2 if upper else 0)) // (j + 3)
        power = (power * a + shift) // _SCALE
        divided = power + (divided * b + shift) // _SCALE
    return c, h


def _corner(driver: Row, x: int, y: int, upper: bool) -> tuple[Row, Row]:
    """Bound contributions from completed triangular knots and the current one.

    For pole x=exp(-k) scale the response by k²/(1-x)². A unit hat
    centered j>=1 samples ago contributes x^(j-1). The current half hat
    contributes c(x)=(-log(x)-1+x)/(1-x)². The divided difference of
    past contributions obeys another linear recurrence. All past terms
    increase with either pole. The present coefficients decrease, except
    for the minus sign on the divided difference applied by the caller.
    """
    shift = _SCALE - 1 if upper else 0
    first = second = 0
    one, two = [], []
    for u in driver:
        one.append(first)
        two.append(second)
        second = first + (y * second + shift) // _SCALE
        first = u * _SCALE + (x * first + shift) // _SCALE
    return tuple(one), tuple(two)


def _limits(driver: Row, x0: int, x1: int, y0: int, y1: int) -> tuple[Row, ...]:
    """Elementwise enclosure of the first and divided-difference columns."""
    # Only the current coefficient of the first column decreases. Use
    # the opposite x endpoint for it and the same corner for the second.
    a, b = _corner(driver, x0, y0, False)
    c, d = _corner(driver, x1, y1, True)
    ca, ha = _coefficients(x0, y0, True)
    cb, hb = _coefficients(x1, y1, False)
    return (
        tuple(v + cb * u for v, u in zip(a, driver, strict=True)),
        tuple(v + ca * u for v, u in zip(c, driver, strict=True)),
        tuple(v - ha * u for v, u in zip(b, driver, strict=True)),
        tuple(v - hb * u for v, u in zip(d, driver, strict=True)),
    )


def _dot(a: Row, b: Row) -> int:
    return sum(map(mul, a, b))


class DoseBound:
    """Exclude relative waveform RMSE at every pole pair in a closed box."""

    def __init__(
        self,
        observed: Iterable[float | Fraction],
        driver: Iterable[float | Fraction],
        relative_limit: float = 0.5,
    ):
        self.d = _vector(observed)
        self.u = _vector(driver)
        if len(self.d) != len(self.u) or len(self.d) < 3:
            raise ValueError("Expected aligned unit-grid contrast samples")
        if self.u[0] or min(self.u) < 0:
            raise ValueError("Expected a nonnegative input starting at zero")
        # Score from the first active knot, as in input_contrast_revision.
        start = next(i for i, v in enumerate(self.u) if v)
        self.d = (0,) * start + self.d[start:]
        if not any(self.d):
            raise ValueError("No observed signal from the first active knot")
        if not 0 <= relative_limit <= 1:
            raise ValueError("Invalid relative error limit")
        self.limit = _round(relative_limit, True)
        self.energy = _dot(self.d, self.d)

    def excludes(self, x0: float, x1: float, y0: float, y1: float) -> bool:
        """True proves no matching dose response. False is inconclusive.

        Write the scaled two-column matrix as M+E with midpoint M and
        elementwise |E|<=R. The inverse Gram trace bound below gives
        ||E b|| <= eps ||M b|| for every gain vector b. A projection of d
        onto M+E has norm <= ||d||, hence ||E b|| <= eps/(1-eps) ||d||.
        The distance to M may exceed that to M+E by at most this amount.
        """
        if not (0.875 <= x0 <= x1 <= 1 and 0.875 <= y0 <= y1 <= 1):
            raise ValueError("Expected both pole intervals inside [7/8, 1]")
        lo, hi, low, high = _limits(
            self.u,
            _round(x0, False),
            _round(x1, True),
            _round(y0, False),
            _round(y1, True),
        )
        # Double both the centers and radii to avoid fractional arithmetic.
        a, b = tuple(map(add, lo, hi)), tuple(map(add, low, high))
        ra, rb = tuple(map(sub, hi, lo)), tuple(map(sub, high, low))
        aa, ab, bb = _dot(a, a), _dot(a, b), _dot(b, b)
        det = aa * bb - ab * ab
        if det <= 0:
            return False
        da, db = _dot(self.d, a), _dot(self.d, b)
        denom = det * self.energy
        residual = denom - (bb * da * da - 2 * ab * da * db + aa * db * db)
        lower = isqrt(residual * _SCALE**2 // denom)
        # Bound ||E (M^T M)^(-1/2)||_F by contracting the absolute Gram
        # inverse with R^T R, then round its square root upward.
        perturb = bb * _dot(ra, ra) + 2 * abs(ab) * _dot(ra, rb) + aa * _dot(rb, rb)
        eps = isqrt(perturb * _SCALE**2 // det) + 1
        return eps < _SCALE and (lower - self.limit) * (_SCALE - eps) > eps * _SCALE
