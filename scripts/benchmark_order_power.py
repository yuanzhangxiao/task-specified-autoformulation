"""Prospective power for the scalar order check in a clean benchmark design.

Use one preregistered pair of runs on the same clock, with identical known
forcing, shared parameters and an exactly ordered scalar start. All other
preparation must be common. The scalar is a differential state. Any other
upstream histories must coincide under the null. These scientific conditions
must be verified by the caller before invoking the numerical check.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from scipy.special import log_ndtr, ndtri


@dataclass(frozen=True)
class OrderPower:
    """Design diagnostics. No model, fitted residual or noisy observation enters."""

    post_start_count: int
    gap_cutoff: float
    smallest_true_gap: float
    probability_of_rejection: float


def anticipate(
    time: np.ndarray,
    lower: np.ndarray,
    higher: np.ndarray,
    *,
    sigma: float,
    alpha: float,
    stride: int = 1,
) -> OrderPower:
    """Power against a specified clean pair with independent Gaussian readings.

    Reject if any observed higher-minus-lower gap falls below a one-sided
    Bonferroni cutoff. Compute the probability from independent tail events.
    Thin only the observation grid, always retaining the endpoint.
    """
    t, low, high = (np.asarray(a, dtype=float) for a in (time, lower, higher))
    if (
        t.ndim != 1
        or len(t) < 2
        or t.shape != low.shape
        or t.shape != high.shape
        or not np.all(np.isfinite([t, low, high]))
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("Expected aligned finite values on an increasing clock")
    if high[0] <= low[0]:
        raise ValueError("Exact starting order required")
    if (
        not isfinite(sigma)
        or sigma <= 0
        or not 0 < alpha < 0.5
        or type(stride) is not int
        or stride < 1
    ):
        raise ValueError("Expected positive SD, valid tail area and integer stride")
    take = np.arange(0, len(t), stride)
    if take[-1] != len(t) - 1:
        take = np.append(take, len(t) - 1)
    gaps = (high - low)[take[1:]]
    scale = sqrt(2.0) * sigma
    cutoff = float(ndtri(alpha / len(gaps))) * scale
    if not np.all(np.isfinite(gaps)) or not isfinite(cutoff):
        raise ValueError("Invalid units for gap calculation")
    log_survive = log_ndtr((gaps - cutoff) / scale)
    chance = float(-np.expm1(np.sum(log_survive)))
    return OrderPower(len(gaps), cutoff, float(gaps.min()), chance)
