"""Effect sizes from orthonormal contrasts, in units of the measured output."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, gammainccinv, ndtr
from scipy.stats import ncx2


def validate(n: int, power: float) -> None:
    if type(n) is not int or n < 1 or power < 0 or not math.isfinite(power):
        raise ValueError("Expected positive dimension and finite squared norm")


def rms(n: int, power: float, sd: float) -> float:
    """Ordinary RMS of noiseless pair differences for disjoint matched pairs."""
    validate(n, power)
    if not 0 < sd < math.inf:
        raise ValueError("Expected a positive measurement SD")
    return sd * math.sqrt(2 * (power / n))


def _root(n: int, t: float, level: float) -> float:
    """Invert the CDF for its noncentrality. Clip empty tails at zero."""

    def difference(lam: float) -> float:
        if lam == 0:
            return float(gammainc(n / 2, t / 2)) - level
        return float(ncx2.cdf(t, n, lam)) - level

    if difference(0) <= 0:
        return 0.0
    # Triangle inequality supplies an upper bracket even for noncentral tails.
    hi = (math.sqrt(t) + math.sqrt(2 * gammainccinv(n / 2, level / 2))) ** 2
    return brentq(difference, 0.0, hi, xtol=1e-12, rtol=1e-12)


def interval(n: int, t: float, sd: float, alpha: float) -> tuple[float, float | None]:
    """Invert a noncentral chi-square test. Failure only widens the interval."""
    validate(n, t)
    if not 0 < alpha < 1 or not 0 < sd < math.inf:
        raise ValueError("Invalid significance level or observation scale")
    # The special function can converge slowly for extreme noncentralities.
    if t > 1e8:
        return 0.0, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            lo = rms(n, _root(n, t, 1 - alpha / 2), sd)
            hi = rms(n, _root(n, t, alpha / 2), sd)
            if not 0 <= lo <= hi < math.inf:
                return 0.0, None
            return lo, hi
    except (ArithmeticError, ValueError, RuntimeError, RuntimeWarning):
        return 0.0, None


def power_at(n: int, delta: float, sd: float, alpha: float) -> float:
    """Chance the lower confidence limit exceeds zero at the declared effect."""
    if not (0 < alpha < 1 and 0 < sd < math.inf and 0 < delta < math.inf):
        raise ValueError("Invalid size, SD or significance level")
    validate(n, 0)
    # n * (delta/sd)^2/2 is the noncentrality in observation-noise units.
    cut = 2 * gammainccinv(n / 2, alpha / 2)
    lam = n * (delta / sd) ** 2 / 2
    if math.sqrt(lam) > math.sqrt(cut) + 10:
        return 1.0  # Tail below binary64 precision by one-dimensional projection.
    return float(ncx2.sf(cut, n, lam))


@dataclass(frozen=True)
class Summary:
    """One block of exact-design comparisons. No graph is needed."""

    dimension: int
    lower: float
    upper: float | None
    power_at_delta: float
    evidence: str


def summarize(x: np.ndarray, sd: float, delta: float, alpha: float) -> Summary:
    n = len(x)
    lo, hi = interval(n, float(x @ x), sd, alpha)
    if hi is None:
        finding = "numerically_unresolved"
    elif lo > delta:
        finding = "above"
    elif hi <= delta:
        finding = "at_or_below"
    else:
        finding = "unresolved"
    return Summary(n, lo, hi, power_at(n, delta, sd, alpha), finding)


def tails(k: int, shrink: np.ndarray, signal: np.ndarray, cut: float) -> np.ndarray:
    """Posterior probability of exceeding a squared radius in a rank-k slab."""
    quantile = cut / shrink
    noncentral = shrink * signal
    if k == 1:
        shift = np.sqrt(noncentral)
        limit = np.sqrt(quantile)
        return ndtr(shift - limit) + ndtr(-shift - limit)
    if np.any(noncentral > 1e8):
        raise ArithmeticError("Noncentrality outside the numerical regime")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            result = np.asarray(ncx2.sf(quantile, k, noncentral))
        except RuntimeWarning as exc:
            raise ArithmeticError("Unresolved noncentral tail") from exc
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite posterior tail")
    return result
