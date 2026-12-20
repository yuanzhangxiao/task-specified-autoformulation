"""Local parameter amplification from fitting curves to new waveforms."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TOL = 1e-8
RIDGE = 1e-4


def _rms_matrix(jac: np.ndarray) -> np.ndarray:
    if jac.ndim != 2 or min(jac.shape) == 0 or not np.isfinite(jac).all():
        raise ValueError("Expect a nonempty finite sample by coordinate matrix")
    return jac / math.sqrt(len(jac))


def _gains(matrix: np.ndarray) -> tuple[float, float]:
    return (
        float(np.linalg.norm(matrix, ord=2)),
        float(np.linalg.norm(matrix) / math.sqrt(matrix.shape[1])),
    )


@dataclass(frozen=True)
class Geometry:
    basis: np.ndarray
    singular: np.ndarray
    rank: int
    count: int

    def summarize(self) -> dict:
        return {
            "events": self.count,
            "dimension": len(self.singular),
            "rank": self.rank,
            "singular": self.singular.tolist(),
            "envelope": math.sqrt(self.count),
        }

    def measure(self, jac: np.ndarray) -> dict:
        """Separate invisible directions from small finite gains."""
        b = _rms_matrix(jac)
        response = b @ self.basis
        total = np.linalg.norm(b)
        unseen = (
            float(np.linalg.norm(response[:, self.rank :]) / total) if total else 0.0
        )
        ridge = np.hypot(self.singular, RIDGE * self.singular[0])
        regularized, _ = _gains(response / ridge)
        worst, rms = _gains(response[:, : self.rank] / self.singular[: self.rank])
        unresolved = unseen > TOL
        return {
            "null_fraction": unseen,
            "unresolved": unresolved,
            "gain": None if unresolved else worst,
            "rms_gain": None if unresolved else rms,
            "ridge_gain": regularized,
            "outside": None
            if unresolved
            else bool(worst > math.sqrt(self.count) * (1 + TOL)),
        }


def decompose(training: list[np.ndarray]) -> Geometry:
    """Factor the equal-event, within-event RMS Jacobian without normal equations."""
    if not training:
        raise ValueError("No fitting events")
    a = np.vstack([_rms_matrix(jac) for jac in training]) / math.sqrt(len(training))
    _, s, vt = np.linalg.svd(a, full_matrices=a.shape[0] < a.shape[1])
    if s[0] <= 0:
        raise ValueError("No local fitting response")
    rank = int(np.sum(s > s[0] * TOL))
    return Geometry(vt.T, np.pad(s, (0, len(vt) - len(s))), rank, len(training))
