"""Model-specific likelihood ratios on independent current and memory contrasts."""

from __future__ import annotations

from dataclasses import dataclass
from math import log, log1p, sqrt

import numpy as np
from scipy.special import logsumexp

from . import bank, geometry, ordered


@dataclass(frozen=True)
class Basis:
    """Simulate only the predictive span and the squared residual radius."""

    vectors: np.ndarray

    @classmethod
    def build(cls, projected: np.ndarray) -> Basis:
        # Any orthonormal completion is allowed. Truncate nothing by rank tolerance.
        return cls(np.linalg.qr(projected, mode="reduced")[0])

    def sample(self, data: np.ndarray, n: int, rng: np.random.Generator):
        d, r = self.vectors.shape
        if data.shape != (d,):
            raise ValueError("Different projection")
        samples = rng.standard_normal((n, r))
        samples[0] = data @ self.vectors
        radii = np.einsum("ij,ij->i", samples, samples)
        if d > r:
            radii[1:] += rng.chisquare(d - r, size=n - 1)
        radii[0] = float(data @ data)
        return samples, radii


@dataclass(frozen=True)
class Ratio:
    """log N(m,I+LL') / N(0,I). The fitted mean is L times the fit coordinates."""

    linear: np.ndarray
    discount: np.ndarray
    right: np.ndarray
    constant: float

    @classmethod
    def build(cls, loadings: np.ndarray) -> Ratio:
        left, s, v = np.linalg.svd(loadings, full_matrices=False)
        weight = s / np.sqrt(1 + s * s)
        return cls(
            left * weight,
            1 / np.sqrt(1 + s * s),
            v,
            -0.5 * float(np.log1p(s * s).sum()),
        )

    def scores(self, pos: np.ndarray, x: np.ndarray, z: np.ndarray | None = None):
        """Expand the quadratic with a separated row and column transformation."""
        # Coordinates c=V pos. The linear cross term is s*c/(1+s*s).
        # The component of pos in the null space must not shift the score.
        coeff = self.right @ pos
        shift = self.discount * coeff
        offset = self.constant - 0.5 * float(coeff @ coeff)
        if z is None:
            w = x @ self.linear + shift
        else:
            r = x.shape[1]
            w = (x @ self.linear[:r] + shift)[:, None, :] + (
                z @ self.linear[r:]
            ).reshape(len(x), len(x), len(shift))
        return offset + 0.5 * np.einsum("...j,...j->...", w, w)


def _wide(sq: np.ndarray, d: int) -> np.ndarray:
    if d == 0:
        return np.zeros_like(sq)
    extra = 4 / sqrt(d)
    return 0.5 * (sq * (extra / (1 + extra)) - d * log1p(extra))


@dataclass(frozen=True)
class Test:
    """The law and the synthetic null sample sizes are fixed before reading B."""

    grid: ordered.Grid
    reserve: float
    xb: Basis
    zb: Basis
    maps: tuple
    current: Ratio
    history: Ratio | None

    @classmethod
    def prepare(
        cls, m: bank.Bank, g: geometry.Geometry, grid: ordered.Grid, reserve: float
    ):
        if not 0 < reserve < 1:
            raise ValueError("Require a positive, proper test reserve")
        x, z = g.basis(m.design.rho)
        # The common terms cancel on both blocks. No fitted data enter the basis.
        end = m.models[-1].forecast
        start = m.models[0].forecast.shape[1]
        xb = Basis.build(x @ end[:, start:])
        zb = Basis.build(z @ end[:, m.models[1].forecast.shape[1] :])
        c = xb.vectors.T @ (x @ m.models[1].forecast)
        h = np.vstack([xb.vectors.T @ (x @ end), zb.vectors.T @ (z @ end)])
        return cls(
            grid,
            reserve,
            xb,
            zb,
            (x, z),
            Ratio.build(c),
            Ratio.build(h) if len(m.models) == 3 else None,
        )

    def sample(self, b: np.ndarray, rng: np.random.Generator) -> tuple:
        x, z = (k @ b for k in self.maps)
        n = self.grid.size
        a, d = self.xb.sample(x, n, rng)
        e, f = self.zb.sample(z, n * n, rng)
        return a, d, e, f.reshape(n, n)

    def scores(self, samples: tuple, pos: tuple, log_weights: np.ndarray) -> tuple:
        """A conditional mixture over active classes and a direction-free reserve."""
        x, xx, z, zz = samples
        p, q = (k.shape[0] for k in self.maps)
        w = log_weights[1:]
        w = w - logsumexp(w) + log1p(-self.reserve)
        spare = log(self.reserve / 2)
        c = np.logaddexp(w[0] + self.current.scores(pos[1], x), spare + _wide(xx, p))
        h = spare + _wide(xx[:, None] + zz, p + q)
        if self.history is not None:
            h = np.logaddexp(w[1] + self.history.scores(pos[2], x, z), h)
        return c, h

    def decide(
        self,
        b: np.ndarray,
        pos: tuple,
        log_weights: np.ndarray,
        rng: np.random.Generator,
    ) -> dict:
        dims = tuple(k.shape[0] for k in self.maps)
        if not sum(dims):
            return {
                "ordered": 0,
                "ordinary": 0,
                "energy": 0,
                "response_rank": None,
                "history_rank": None,
                "log_current": None,
                "log_history": None,
            }
        samples = self.sample(b, rng)
        c, h = self.scores(samples, pos, log_weights)
        joint, ordinary = ordered.allocation(self.grid, c, h, memory=bool(dims[1]))
        x2, z2 = samples[1][0], samples[3][0, 0]
        bonus = (
            ordered._top(h, self.grid.capacity) if dims[1] else np.zeros_like(h, bool)
        )
        combined = np.logaddexp(c[:, None], h + log(2) * bonus)
        return {
            "ordered": int(joint[0, 0]),
            "ordinary": int(ordinary[0, 0]),
            "energy": ordered.energy(self.grid, x2, z2, dims),
            "response_rank": int(np.count_nonzero(combined >= combined[0, 0])),
            "history_rank": int(np.count_nonzero(h[0] >= h[0, 0])) if dims[1] else None,
            "log_current": float(c[0]),
            "log_history": float(h[0, 0]),
        }
