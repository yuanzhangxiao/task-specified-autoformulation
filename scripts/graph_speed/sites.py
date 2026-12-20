"""Find existing influences and profile their marginal contribution."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

LIMIT = 0.75


@dataclass(frozen=True, order=True)
class Site:
    """Apply the same bounded time change to every member of a feedback loop."""

    members: tuple[int, ...]
    driver: int
    even: bool

    def json(self):
        return {"members": list(self.members), "driver": self.driver, "even": self.even}

    def value(self, x, sqrt):
        h = x[self.driver]
        phi = h / sqrt(1 + h * h)
        return phi**2 if self.even else phi


def families(edges: np.ndarray, levels: list[int]) -> list[Site]:
    """Use only drivers already entering every component equation."""
    d = np.asarray(edges, bool)
    if (
        d.ndim != 2
        or d.shape[0] != d.shape[1]
        or len(set(levels)) != len(levels)
        or any(not isinstance(k, int) or not 0 <= k < len(d) for k in levels)
    ):
        raise ValueError("Invalid level list or adjacency matrix")
    eligible = sorted(levels)
    graph = d[np.ix_(eligible, eligible)]
    size, labels = connected_components(
        csr_matrix(graph), directed=True, connection="strong"
    )
    result = []
    for i in range(size):
        block = tuple(eligible[j] for j in np.flatnonzero(labels == i))
        shared = np.all(d[list(block)], axis=0)
        for k in np.flatnonzero(shared):
            for even in (False, True):
                result.append(Site(block, int(k), even))
    return sorted(result)


def change(x, f, sites, values, sqrt):
    """A linear superposition is used at zero for derivatives only."""
    scale = [1.0] * len(f)
    for site, a in zip(sites, values, strict=True):
        delta = a * site.value(x, sqrt)
        for i in site.members:
            scale[i] += delta
    return [g * h for g, h in zip(f, scale, strict=True)]


def _gain(r, d):
    """Minimize the scalar quadratic over [-LIMIT, LIMIT]."""
    inner = (r @ d).ravel()
    size = np.sum(d * d, axis=0)
    step = np.clip(
        np.divide(-inner, size, out=np.zeros_like(inner), where=size > 0), -LIMIT, LIMIT
    )
    gain = -2 * step * inner - step**2 * size
    return np.maximum(0, gain), step


def screen(residual, jacobian, directions):
    """Rank possible extensions after profiling the old coefficients.

    The guarantee is for the local linearization with unconstrained nuisance
    increments in the retained numerical column space only.
    """
    r, j, s = (np.asarray(z, dtype=float) for z in (residual, jacobian, directions))
    if (
        r.ndim != 1
        or j.ndim != 2
        or s.ndim != 2
        or not r.size
        or not s.shape[1]
        or len(j) != len(r)
        or len(s) != len(r)
        or not all(np.isfinite(z).all() for z in (r, j, s))
    ):
        raise ValueError("Nonfinite or misaligned sensitivity matrix")
    norms = np.linalg.norm(j, axis=0)
    x = j[:, norms > 0] / norms[norms > 0]
    if x.shape[1]:
        q, b, _ = np.linalg.svd(x, full_matrices=False)
        q = q[:, b > b[0] * max(x.shape) * np.finfo(float).eps]
    else:
        q = np.empty((len(r), 0))
    r0 = r - q @ (q.T @ r)
    v = s - q @ (q.T @ s)
    # A change already spanned by refitting has no first-order gain.
    keep = (
        np.linalg.norm(v, axis=0)
        > np.linalg.norm(s, axis=0) * max(j.shape) * np.finfo(float).eps
    )
    v[:, ~keep] = 0
    after, step = _gain(r0, v)
    raw, fixed = _gain(r, s)
    old = float(r @ r)
    left = float(r0 @ r0)
    if not all(isfinite(x) for x in [old, left, *after, *raw]):
        raise ArithmeticError("Unresolved local improvement")
    choices = {}
    for method, gain, loss in (("raw", raw, old), ("profile", after, left)):
        k = int(np.argmax(gain))
        choices[method] = k if gain[k] > max(1e-30, 1e-12 * loss) else None
    return {
        "loss": old,
        "after_refit": left,
        "rank": q.shape[1],
        "raw": raw.tolist(),
        "raw_step": fixed.tolist(),
        "profile": after.tolist(),
        "profile_step": step.tolist(),
        "choices": choices,
    }
