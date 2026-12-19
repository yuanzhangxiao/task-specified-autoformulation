"""Condition a fitted predictive mixture on the means permitted by a graph.

All vectors below are whitened. Each null can have arbitrary means in a
different equality subspace. The error scale and starts must be known.
These are single-look tests, separate from the frozen forecasting decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.special import logsumexp

from . import bayes, causal_assess
from .topology import Clause


@dataclass(frozen=True)
class Mixture:
    """Prespecified predictive laws with spherical variance at least one."""

    means: np.ndarray
    log_weights: np.ndarray
    sd: np.ndarray

    def __post_init__(self):
        if (
            self.means.ndim != 2
            or not all(self.means.shape)
            or self.log_weights.shape != (self.means.shape[0],)
            or self.sd.shape != self.log_weights.shape
            or np.any(self.sd < 1)
            or any(
                not np.isfinite(a).all()
                for a in (self.means, self.sd, self.log_weights)
            )
        ):
            raise ValueError("Expected finite fitted means and scales at least one")
        object.__setattr__(self, "log_weights", bayes.normalize(self.log_weights))

    @classmethod
    def bank(cls, issued: dict, sd: dict, reserve: float = 0.10) -> Mixture:
        """Use previously issued means plus a diffuse spherical alternative."""
        members = issued["members"]
        names = sorted(members)
        if (
            not 0 <= reserve < 1
            or not sd
            or any(v <= 0 or not np.isfinite(v) for v in sd.values())
            or "constant" not in names
        ):
            raise ValueError("Need a training-only roster and positive measurement SD")
        means = np.vstack(
            [causal_assess._values(members[n]["prediction"], sd) for n in names]
        )
        scale = np.ones(len(names))
        weights = bayes.normalize(
            np.array(
                [-causal_assess.POLICY["log_price"] * members[n]["cost"] for n in names]
            )
        )
        if reserve:
            extra = np.array([1.25, 2.0, 4.0, 8.0, 16.0])
            # The reserve represents deviations around the original level
            # with no graph label. It does not assert a scientific mechanism.
            center = means[names.index("constant")]
            means = np.vstack((means, np.tile(center, (len(extra), 1))))
            weights = np.r_[
                weights + log(1 - reserve),
                np.full(len(extra), log(reserve / len(extra))),
            ]
            scale = np.r_[scale, extra]
        return cls(means, weights, scale)

    def density(self, samples: np.ndarray) -> np.ndarray:
        """Log mixture at rows of samples, omitting the unit Gaussian constant."""
        y = _rows(samples, self.means.shape[1])
        return _density(y, self.means, self.log_weights, self.sd)


def _rows(samples: np.ndarray, n: int) -> np.ndarray:
    y = np.atleast_2d(np.asarray(samples, float))
    if y.ndim != 2 or not len(y) or y.shape[1] != n or not np.isfinite(y).all():
        raise ValueError("Invalid assessment samples")
    return y


def _density(
    y: np.ndarray, means: np.ndarray, prior: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    columns = []
    for m, w, s in zip(means, prior, sd, strict=True):
        z = (y - m) / s
        columns.append(w - y.shape[1] * log(s) - 0.5 * np.einsum("ij,ij->i", z, z))
    out = logsumexp(np.column_stack(columns), axis=1)
    if not np.isfinite(out).all():
        raise ArithmeticError("Unresolved mixture density")
    return out


@dataclass(frozen=True)
class Projection:
    """Orthonormal coordinates of group means, without a dense n by n basis."""

    inverse: np.ndarray
    sizes: np.ndarray
    order: np.ndarray
    offsets: np.ndarray

    @classmethod
    def build(cls, groups: np.ndarray) -> Projection:
        g = np.asarray(groups)
        if g.ndim != 1 or len(g) == 0 or g.dtype.kind not in "iu":
            raise ValueError("Expected nonempty integer labels")
        _, index, sizes = np.unique(g, return_inverse=True, return_counts=True)
        return cls(
            index,
            sizes,
            np.argsort(index, kind="stable"),
            np.cumsum(np.r_[0, sizes[:-1]]),
        )

    @property
    def dimensions(self) -> int:
        """Number of independent contrasts forced to vanish."""
        return len(self.inverse) - len(self.sizes)

    def reduce(self, x: np.ndarray) -> np.ndarray:
        a = _rows(x, len(self.inverse))
        totals = np.add.reduceat(a[:, self.order], self.offsets, axis=1)
        return totals / np.sqrt(self.sizes)

    def residual(self, x: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
        return x - (coordinates / np.sqrt(self.sizes))[:, self.inverse]


@dataclass(frozen=True)
class Score:
    """Vectors of log evidence under the original and conditional rules."""

    profile: np.ndarray
    nuisance: np.ndarray
    contrasts: int

    @property
    def conditioned(self) -> np.ndarray:
        return self.profile - self.nuisance


def score(
    law: Mixture,
    group: Projection,
    samples: np.ndarray,
    *,
    logs: np.ndarray | None = None,
) -> Score:
    """log q(Y)/sup p(Y) and log q(PY), both with constants removed."""
    y = _rows(samples, law.means.shape[1])
    joint = law.density(y) if logs is None else np.asarray(logs, float)
    if joint.shape != (len(y),) or not np.isfinite(joint).all():
        raise ValueError("Unexpected log density")
    if group.dimensions == 0:
        if len(group.inverse) != y.shape[1]:
            raise ValueError("Invalid group width")
        return Score(joint, joint, 0)
    x = group.reduce(y)
    residual = group.residual(y, x)
    nuisance = _density(x, group.reduce(law.means), law.log_weights, law.sd)
    prof = joint + 0.5 * np.einsum("ij,ij->i", residual, residual)
    if not np.isfinite(prof).all():
        raise ArithmeticError("Unresolved projection")
    return Score(prof, np.minimum(0.0, nuisance), group.dimensions)


def partition(envelope: causal_assess.EqualityEnvelope, absent: Clause) -> Projection:
    """Pool only observed comparisons forced to agree by the missing paths."""
    return Projection.build(envelope.partition(causal_assess.closed(absent)))


def threshold(alpha: float) -> float:
    if not 0 < alpha < 1:
        raise ValueError("Invalid family risk")
    return -log(alpha)
