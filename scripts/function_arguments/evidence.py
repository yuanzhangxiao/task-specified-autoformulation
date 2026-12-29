"""Partial regression with one entire training event omitted at a time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .terms import array


def _basis(a: np.ndarray) -> np.ndarray:
    """Use a common orthonormal basis, independent of nuisance column units."""
    scale = np.max(abs(a), axis=0)
    a = a[:, scale > 0] / scale[scale > 0]
    u, s, _ = np.linalg.svd(a / np.linalg.norm(a, axis=0), full_matrices=False)
    return u[:, s > 1e-10 * s.max(initial=0.0)]


def _norm2(a: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, a)


@dataclass(frozen=True)
class Fold:
    """Inverse deletion update for one event, stored as two thin factors."""

    rows: np.ndarray
    q: np.ndarray
    dual: np.ndarray
    error: np.ndarray

    @classmethod
    def make(cls, rows: np.ndarray, q: np.ndarray, r: np.ndarray) -> Fold | None:
        a = q[rows]
        gram = np.eye(a.shape[1]) - a.T @ a
        if np.linalg.eigvalsh(gram).min(initial=1) <= 1e-10:
            # Some nuisance combination is seen only on the omitted event.
            return None
        dual = np.linalg.solve(gram, a.T)
        error = r[rows] + a @ (dual @ r[rows])
        return cls(rows, a, dual, error)


@dataclass(frozen=True)
class Scores:
    """Arrays correspond to trials, never to individual data points."""

    score: np.ndarray
    full: np.ndarray
    improved: np.ndarray
    redundant: np.ndarray
    unsupported: np.ndarray
    directions: np.ndarray


@dataclass(frozen=True)
class Evidence:
    """A shared refit design and optional map from local rates to observations."""

    q: np.ndarray
    residual: np.ndarray
    folds: list[Fold]
    projection: np.ndarray | None
    events: int
    status: str

    @classmethod
    def make(cls, m: int, residual, nuisance, groups, projection=None) -> Evidence:
        r, a = array(residual), array(nuisance)
        g = np.asarray(groups)
        if r.ndim == 1:
            r = r[:, None]
        if (
            not r.size
            or r.ndim != 2
            or a.ndim != 2
            or len(a) != len(r)
            or g.shape != (len(r),)
            or g.dtype.kind not in "iufUS"
            or (g.dtype.kind == "f" and not np.isfinite(g).all())
        ):
            raise ValueError("Expected aligned residuals, nuisance columns and events")
        if projection is None:
            if len(r) != m:
                raise ValueError("Coordinates must cover all rows without projection")
            p = None
        else:
            p = array(projection)
            if p.shape != (len(r), m):
                raise ValueError("Expected one projection column per coordinate pair")
            # A common scalar is absorbed into the fitted gain.
            p = p / (abs(p).max() or 1.0)
        labels, index = np.unique(g, return_inverse=True)
        q = _basis(a)
        r = r / (abs(r).max() or 1.0)
        z = r - q @ (q.T @ r)
        folds = []
        status = "ready"
        if len(labels) < 2:
            status = "insufficient_events"
        elif np.linalg.norm(z) <= 1e-10 * np.linalg.norm(r):
            status = "no_residual_after_refit"
        else:
            for i in range(len(labels)):
                fold = Fold.make(np.flatnonzero(index == i), q, z)
                if fold is None:
                    status = "nuisance_not_identified_across_events"
                    break
                folds.append(fold)
        return cls(q, z, folds, p, len(labels), status)

    def scores(self, local: np.ndarray) -> Scores:
        """Score a batch with one signed gain per response, shared across events."""
        if self.status != "ready":
            raise ValueError("Unavailable training evidence")
        p = self.projection
        v = local if p is None else local @ p.T
        z = v - (v @ self.q) @ self.q.T
        norm = _norm2(z)
        redundant = norm <= 1e-20 * _norm2(v)
        if p is not None:
            redundant |= _norm2(v) <= 1e-24 * np.sum(p * p) * _norm2(local)
        cross = z @ self.residual
        full = _norm2(cross) / np.where(redundant, 1, norm) / np.sum(self.residual**2)
        unsupported = np.zeros(len(v), bool)
        improved = np.zeros(len(v), int)
        reduction = np.zeros(len(v))
        baseline = 0.0
        for fold in self.folds:
            part = z[:, fold.rows]
            held = part + (part @ fold.q) @ fold.dual
            # Subtract the omitted block's leverage-adjusted contribution.
            # This is identical to profiling on all remaining rows.
            denom = norm - np.einsum("ij,ij->i", part, held)
            unsupported |= denom <= 1e-10 * norm
            gain = (cross - part @ fold.error) / np.where(unsupported, 1, denom)[
                :, None
            ]
            delta = 2 * np.einsum("ij,ij->i", held @ fold.error, gain)
            delta -= _norm2(held) * _norm2(gain)
            baseline += float(np.sum(fold.error**2))
            reduction += delta
            improved += delta > 1e-12 * np.sum(fold.error**2)
        return Scores(
            np.minimum(1.0, reduction / baseline),
            np.minimum(1.0, full),
            improved,
            redundant,
            unsupported & ~redundant,
            z / np.sqrt(np.where(redundant, 1, norm))[:, None],
        )
