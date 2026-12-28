"""Sensor hypotheses, conditional on the frozen traces and calibration design."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from scripts.pathway_assessment.geometry import _reduce


@dataclass(frozen=True)
class Policy:
    """All scales in sensor units. Alpha controls a single prespecified claim."""

    tolerance: float
    alpha: float
    threshold: float
    bias: float = 0.0
    contamination: float = 0.0

    def __post_init__(self):
        if not 0 <= self.bias < self.tolerance < math.inf:
            raise ValueError("Require tolerance above a nonnegative bias allowance")
        if not (
            1e-10 <= self.alpha <= 1 - 1e-10 and 1e-10 <= self.threshold <= 1 - 1e-8
        ):
            raise ValueError("Invalid decision probabilities")
        if not 0 <= self.contamination < 1:
            raise ValueError("Invalid outside mass")

    @property
    def low(self) -> float:
        return self.tolerance - self.bias

    @property
    def high(self) -> float:
        return self.tolerance + self.bias


@dataclass(frozen=True)
class Instrument:
    """Independent positions, known exchangeable errors within a position."""

    sd: float
    rho: float = 0.0

    def __post_init__(self):
        if not (0 < self.sd < math.inf and 0 <= self.rho <= 1):
            raise ValueError("Need a positive known SD and correlation in [0, 1]")

    def effective(self, repeats: int) -> float:
        """SD of the average of the readings at one position."""
        if type(repeats) is not int or repeats < 1:
            raise ValueError("Need a positive integer repeat count")
        return self.sd * math.sqrt(self.rho + (1 - self.rho) / repeats)


def norm(values: np.ndarray) -> np.ndarray:
    """Scaled Euclidean norms, avoiding underflow when the units are small."""
    lengths = np.hypot.reduce(values, axis=-1)
    if not np.isfinite(lengths).all():
        raise ArithmeticError("Nonfinite length, use different units")
    return lengths


def rows(values: np.ndarray, n: int) -> np.ndarray:
    """Accept one observation vector or a batch, with positions on axis one."""
    y = np.atleast_2d(np.asarray(values, float))
    if y.ndim != 2 or y.shape[1] != n or not len(y) or not np.isfinite(y).all():
        raise ValueError(f"Expected finite rows with {n} entries")
    return y


def features(values: np.ndarray) -> np.ndarray:
    """Check and add a common calibration offset to untransformed features."""
    x = np.asarray(values, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite feature matrix")
    return np.column_stack((np.ones(len(x)), x))


@dataclass(frozen=True)
class Space:
    """Columns span prospective mean traces, with a single pooled calibration."""

    label: str
    u: np.ndarray

    def __post_init__(self):
        if not self.label or self.u.ndim != 2 or min(self.u.shape) < 1:
            raise ValueError("Expected named nonempty space")
        gram = self.u.T @ self.u
        if not np.allclose(gram, np.eye(self.rank), atol=1e-10, rtol=0):
            raise ValueError("Expected an orthonormal basis")
        # A nearly orthonormal user basis is not itself an exact projector.
        # Repair it before applying UU' or comparing two subspaces.
        if np.linalg.norm(gram - np.eye(self.rank)) > 1e-14:
            object.__setattr__(self, "u", np.linalg.qr(self.u, mode="reduced")[0])
        self.u.setflags(write=False)

    @classmethod
    def affine(cls, name: str, values: np.ndarray) -> Space:
        # Eliminate the intercept and all exact dependencies *before*
        # rounding an SVD. Large offsets can otherwise separate aliases.
        reduced = _reduce(features(values))
        u, singular, _ = np.linalg.svd(reduced, full_matrices=False)
        if singular[-1] < 1e-7 * singular[0]:
            raise ArithmeticError("Unreliable calibration subspace")
        return cls(name, u)

    @property
    def n(self) -> int:
        return len(self.u)

    @property
    def rank(self) -> int:
        return self.u.shape[1]

    @property
    def df(self) -> int:
        return self.n - self.rank

    def residual(self, y: np.ndarray) -> np.ndarray:
        return y - (y @ self.u) @ self.u.T

    def distance(self, y: np.ndarray) -> np.ndarray:
        return norm(self.residual(y)) / math.sqrt(self.n)


@dataclass(frozen=True)
class Panel:
    """First space is proposed, every other space is a declared rival."""

    spaces: tuple[Space, ...]

    def __post_init__(self):
        if len(self.spaces) < 2 or len(set(self.labels)) != len(self.spaces):
            raise ValueError("Need a proposed space and distinctly named rivals")
        if any(s.n != self.n for s in self.spaces):
            raise ValueError("All spaces must use the same positions")

    @property
    def n(self) -> int:
        return self.spaces[0].n

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(s.label for s in self.spaces)

    @property
    def df(self) -> np.ndarray:
        return np.array([s.df for s in self.spaces])

    @property
    def blockage(self) -> str | None:
        """Flag saturated or observationally aliased designs before inference."""
        t = self.spaces[0]
        if t.df == 0:
            return "saturated_proposal"
        for rival in self.spaces[1:]:
            if not rival.df:
                return f"saturated_rival:{rival.label}"
            # Unsafe to distinguish numerical containment from exact aliasing.
            if np.linalg.norm(rival.residual(t.u.T), ord=2) < 1e-10:
                return f"unseparated_spaces:{rival.label}"
        return None

    def require_separation(self) -> None:
        if reason := self.blockage:
            raise ValueError(reason)

    def distances(self, values: np.ndarray) -> np.ndarray:
        """RMS distances for each vector and each calibration space."""
        y = rows(values, self.n)
        return np.column_stack([s.distance(y) for s in self.spaces])

    def check_scale(self, values: np.ndarray, limit: float) -> None:
        """Decline if the requested resolution is too fine for the coordinates."""
        if float(np.max(np.abs(values))) > 1e10 * limit:
            raise ArithmeticError("Recenter or rescale an extreme sensor design")

    def margins(self, distances: np.ndarray, rule: Policy) -> np.ndarray:
        """Positive iff all required comparisons hold with room for bias."""
        return np.minimum(
            rule.low - distances[:, 0], distances[:, 1:].min(axis=1) - rule.high
        )

    def nearest_failure(self, mean: np.ndarray, rule: Policy) -> np.ndarray:
        """One closest mean outside the strict claim for a single vector."""
        self.require_separation()
        y = rows(mean, self.n)
        if len(y) != 1:
            raise ValueError("One prospective mean required")
        d = self.distances(y)[0]
        gaps = np.r_[rule.low - d[0], d[1:] - rule.high]
        idx = int(np.argmin(gaps))
        if gaps[idx] <= 0:
            return y[0].copy()
        space = self.spaces[idx]
        error = space.residual(space.residual(y[0]))
        if norm(error) <= 64 * np.finfo(float).eps * norm(y[0]):
            # Pick a nonzero residual direction without a dense projector.
            ix = int(np.argmin((space.u**2).sum(axis=1)))
            direction = -space.u @ space.u[ix]
            direction[ix] += 1
        else:
            direction = error
        radius = math.sqrt(self.n) * (rule.low if idx == 0 else rule.high)
        return (y[0] - error) + (radius / norm(direction)) * direction
