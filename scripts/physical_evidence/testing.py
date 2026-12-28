"""Fixed-panel tests. No working prior or assumption that a rival is true."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import ncx2

from scripts.probabilistic_assessment.magnitudes import interval

from .geometry import Panel, Policy


def check_sd(sd: float) -> None:
    if not 0 < sd < math.inf:
        raise ValueError("The measurement average needs a known positive SD")


def tails(
    values: np.ndarray, df: np.ndarray, nc: np.ndarray, *, upper: bool
) -> np.ndarray:
    """Noncentral chi-square probabilities. Never subtract a CDF in a small tail."""
    x, k, lam = np.broadcast_arrays(values, df, nc)
    if not (
        np.isfinite(x).all()
        and np.isfinite(lam).all()
        and (x >= 0).all()
        and (k > 0).all()
        and (lam >= 0).all()
    ):
        raise ArithmeticError("Invalid residual distribution")
    # A Gaussian norm deviates by more than sqrt(k)+9 from its noiseless
    # value with probability below exp(-81/2). Avoid extreme noncentralities.
    gap = np.sqrt(x) - np.sqrt(lam)
    far = abs(gap) > np.sqrt(k) + 9
    result = np.array(gap < 0 if upper else gap > 0, dtype=float)
    keep = ~far
    if np.any(keep):
        if np.any(lam[keep] > 1e8):
            raise ArithmeticError("Unresolved extreme noncentrality")
        fn = ncx2.sf if upper else ncx2.cdf
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            try:
                result[keep] = fn(x[keep], k[keep], lam[keep])
            except RuntimeWarning as exc:
                raise ArithmeticError("Noncentral tail failed") from exc
    if not np.isfinite(result).all():
        raise ArithmeticError("Noncentral tail failed")
    return np.clip(result, 0, 1)


def cutoffs(panel: Panel, sd: float, rule: Policy) -> np.ndarray:
    """Squared radii in measurement error units."""
    check_sd(sd)
    t = np.full(len(panel.spaces), rule.high, dtype=float)
    t[0] = rule.low
    return panel.n * (t / sd) ** 2


def p_values(panel: Panel, distance: np.ndarray, sd: float, rule: Policy) -> np.ndarray:
    """An intersection-union test takes the largest of these p-values."""
    panel.require_separation()
    null = cutoffs(panel, sd, rule)
    x = panel.n * (distance / sd) ** 2
    f = panel.df
    p = np.empty_like(x, dtype=float)
    p[:, 0] = tails(x[:, 0], f[0], null[0], upper=False)
    p[:, 1:] = tails(x[:, 1:], f[1:], null[1:], upper=True)
    return np.maximum(p, 1e-15)


@dataclass(frozen=True)
class Window:
    """Simultaneously safe open tolerance interval, possibly empty."""

    above: float | None
    below: float

    @property
    def nonempty(self) -> bool:
        return self.above is not None and self.above < self.below


def tolerance_window(panel: Panel, y: np.ndarray, sd: float, rule: Policy) -> Window:
    """One upper bound on target error and one lower on the nearest rival.

    The unknown nearest rival in the population is fixed. A minimum of all
    individual lower bounds can only exceed its distance if its own bound
    does. The analogous maximum over exploratory targets is not protected.
    """
    panel.require_separation()
    check_sd(sd)
    d = panel.distances(y)
    if len(d) != 1:
        raise ValueError("Expected one assessment")
    bounds = [
        # interval() reports sqrt(2*noncentrality/df) times its SD argument.
        interval(
            s.df,
            panel.n * (x / sd) ** 2,
            sd * math.sqrt(s.df / (2 * panel.n)),
            rule.alpha,
        )
        for s, x in zip(panel.spaces, d[0], strict=True)
    ]
    u = bounds[0][1]
    return Window(
        None if u is None else u + rule.bias,
        min(lo for lo, _ in bounds[1:]) - rule.bias,
    )


@dataclass(frozen=True)
class Power:
    """Dependence-free bounds on the fixed-panel test alone."""

    lower: float
    upper: float
    marginal: tuple[float, ...]


def test_power(panel: Panel, d: np.ndarray, sd: float, rule: Policy) -> Power:
    """Evaluate each test at a proposed noiseless mean and bound joint power."""
    panel.require_separation()
    null = cutoffs(panel, sd, rule)
    true = panel.n * (d / sd) ** 2
    if true.shape != null.shape:
        raise ValueError("Expected one distance per space")
    if null.max() > 1e8:
        raise ArithmeticError("Extreme noncentrality in power inversion")
    f = panel.df
    a = rule.alpha
    cut = np.r_[ncx2.ppf(a, f[0], null[0]), ncx2.isf(a, f[1:], null[1:])]
    p = np.r_[
        tails(cut[0], f[0], true[0], upper=False),
        tails(cut[1:], f[1:], true[1:], upper=True),
    ]
    return Power(
        max(0.0, 1 - float((1 - p).sum())), float(p.min()), tuple(map(float, p))
    )
