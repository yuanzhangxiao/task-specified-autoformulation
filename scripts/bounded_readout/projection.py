"""Exact elimination of the bias and amplitude in a bounded linear readout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class Infeasible(ValueError):
    """Even the unrestricted bounded forcing fails in the supplied box."""


@dataclass(frozen=True)
class Segment:
    offset: np.ndarray
    tangent: np.ndarray
    a: float
    b: float


@dataclass(frozen=True)
class Minimum:
    coefficients: np.ndarray
    tangent: np.ndarray
    residual: np.ndarray


class Polygon:
    """Intersect a coefficient box with the necessary interval inequalities."""

    def __init__(self, box, span=None):
        limits = np.asarray(box, float)
        if (
            limits.shape != (2, 2)
            or (limits[:, 0] > limits[:, 1]).any()
            or not np.isfinite(limits).all()
            or limits[1, 0] <= 0
        ):
            raise ValueError("Expected center and positive amplitude bounds")
        self.box = limits
        normals = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        h = [limits[0, 1], -limits[0, 0], limits[1, 1], -limits[1, 0]]
        if span is not None:
            lo, hi = span
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError("Need ordered finite source limits")
            normals.extend([[1.0, -1.0], [-1.0, -1.0]])
            h.extend([lo, -hi])
            if max(limits[0, 0], hi - limits[1, 1]) > min(
                limits[0, 1], lo + limits[1, 1]
            ):
                raise Infeasible("No bounded drive in the supplied box")
        self.normal = np.array(normals)
        self.maxima = np.asarray(h)
        self.segments = list(self._faces())
        if not self.segments:
            raise Infeasible("Empty set of readout parameters")

    def _faces(self):
        for axis, offset in zip(self.normal, self.maxima, strict=True):
            base = axis * (offset / (axis @ axis))
            v = np.array([-axis[1], axis[0]])
            along = self.normal @ v
            slack = self.maxima - self.normal @ base
            if (slack[along == 0] < -1.0e-13).any():
                continue
            neg, pos = along < 0, along > 0
            a = (slack[neg] / along[neg]).max()
            b = (slack[pos] / along[pos]).min()
            if a <= b:
                yield Segment(base, v, float(a), float(b))

    def solve(self, x, response):
        """Global minimum of ||x beta - response||^2 on the polygon."""
        x = np.asarray(x, float)
        response = np.asarray(response, float)
        if (
            x.shape != (response.size, 2)
            or response.ndim != 1
            or not np.isfinite(x).all()
            or not np.isfinite(response).all()
        ):
            raise ValueError("Expected finite n-by-2 regressors and a response")
        beta = np.linalg.lstsq(x, response, rcond=None)[0]
        if np.all(self.normal @ beta <= self.maxima):
            return Minimum(beta, np.eye(2), x @ beta - response)
        # Compute the constrained minimum on each boundary segment, vertices
        # included. This also handles rank-one and all-zero feature matrices.
        choices = []
        for segment in self.segments:
            t = segment.tangent
            z = x @ t
            slope = float(z @ z)
            u = float(z @ (response - x @ segment.offset)) / slope if slope else 0.0
            inside = segment.a < u < segment.b
            trial = segment.offset + t * min(max(u, segment.a), segment.b)
            choices.append((trial, t[:, None] if inside else np.empty((2, 0))))
        points = np.stack([w[0] for w in choices], axis=1)
        errors = x @ points - response[:, None]
        i = int(np.argmin(np.einsum("ij,ij->j", errors, errors)))
        beta, tangent = choices[i]
        beta = np.clip(beta, *self.box.T)
        return Minimum(beta, tangent, x @ beta - response)


def profile(region, columns, baseline, unit_derivative):
    """Return the optimal response coefficients, error and piecewise derivative.

    columns = [unit bias response, unit amplitude response]
    baseline = known initial response minus observations
    unit_derivative = Jacobian of the second column alone w.r.t. free rates.
    The first column, leakage and initial observation must be fixed here.
    """
    optimum = region.solve(columns, -baseline)
    w = optimum.coefficients
    basis = optimum.tangent
    r = optimum.residual
    jac = w[1] * unit_derivative
    if basis.shape[1]:
        # Differentiate (columns @ basis).T @ residual == 0 on this face.
        z = columns @ basis
        q, sv, t = np.linalg.svd(z, full_matrices=False)
        tol = np.finfo(float).eps * max(z.shape) * sv[0]
        keep = sv > tol
        q = q[:, keep]
        extra = (t[keep] @ basis[1]) / sv[keep]
        jac -= q @ (q.T @ jac + np.outer(extra, r @ unit_derivative))
    return w, r, jac
