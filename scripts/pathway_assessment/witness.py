"""Tests of observable implications of specified interventions.

The design certificate must be fixed independently of endpoint measurements.
It records scientific assumptions, never a match inferred from noisy targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2


@dataclass(frozen=True)
class Pair:
    """Only the named driver is changed, with optional other nodes blocked.

    A blocked node's entire history is set identically in both experiments.
    At each selected time a lag query needs guaranteed equality of the
    current driver value. Earlier histories can differ. No observation of
    the driver's noisy value can supply that guarantee here.
    """

    driver: str
    endpoint: str
    events: tuple[int, int]
    times: tuple[int, ...]
    common_preparation: bool
    isolated_change: bool
    blocked: tuple[str, ...] = ()
    equal_present: bool = False
    algebraic_endpoint: bool = False

    def check(self, *, delayed: bool) -> None:
        names = (self.driver, self.endpoint, *self.blocked)
        if (
            len(set(names)) != len(names)
            or not all(isinstance(s, str) and s for s in names)
            or self.common_preparation is not True
            or self.isolated_change is not True
        ):
            raise ValueError(
                "Need certified isolation, distinct nodes and common starts"
            )
        if delayed and (
            self.equal_present is not True or self.algebraic_endpoint is not True
        ):
            raise ValueError(
                "Distinct delay requires rejoining and an algebraic endpoint"
            )
        if (
            len(self.events) != 2
            or len(set(self.events)) != 2
            or not self.times
            or len(set(self.times)) != len(self.times)
            or any(type(i) is not int or i < 0 for i in (*self.events, *self.times))
        ):
            raise ValueError("Supply two distinct events and unique time indices")


def p_values(
    samples: np.ndarray, sigma: np.ndarray, pair: Pair, *, delayed: bool
) -> np.ndarray:
    """One p-value per independent repetition, no equation-family assumption.

    Rows are observations of a single endpoint with independent Gaussian
    errors. Under no directed route avoiding the blocked nodes, identical
    starts and other forcings imply equal means. For an algebraic endpoint
    at rejoined driver values this equality holds also under no delayed route.
    """
    pair.check(delayed=delayed)
    y, s = np.asarray(samples, float), np.asarray(sigma, float)
    if (
        not y.size
        or y.ndim != 3
        or s.shape != y.shape[1:]
        or not np.isfinite(y).all()
        or not np.isfinite(s).all()
        or (s <= 0).any()
        or max(pair.events) >= y.shape[1]
        or max(pair.times) >= y.shape[2]
    ):
        raise ValueError("Expected [replicate,event,time] and valid noise SD per cell")
    i, j = pair.events
    indices = list(pair.times)
    sd = np.hypot(s[i, indices], s[j, indices])
    z = (y[:, i, indices] - y[:, j, indices]) / sd
    return chi2.sf(np.einsum("ij,ij->i", z, z), len(pair.times))
