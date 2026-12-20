"""Exact relative contrast errors over nested windows after an input change."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import sqrt

import numpy as np
from scipy.sparse import csr_matrix

FLOOR = sqrt(np.finfo(float).eps)


def ends(t: np.ndarray) -> np.ndarray:
    """Include the first interval, each doubling of elapsed time and the end."""
    t = np.asarray(t, float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid comparison clock")
    if len(t) == 2:
        return np.array([0])
    span = t[1:] - t[0]
    if not np.isfinite(span).all():
        raise ValueError("Invalid comparison interval")
    points = [0]
    step = span[0] * 2
    for i, length in enumerate(span):
        if length >= step * (1.0 - 1.0e-12):
            points.append(i)
            while length >= step * (1.0 - 1.0e-12):
                step *= 2
    if points[-1] != len(span) - 1:
        points.append(len(span) - 1)
    return np.asarray(points)


def weights(
    delta: np.ndarray, t: np.ndarray, *, prefix: bool, floor: float = FLOOR
) -> np.ndarray | None:
    """Return coefficient of each sample in a mean normalized loss over prefixes."""
    d = np.asarray(delta, float)
    stop = ends(t) if prefix else ends(t)[-1:]
    if (
        d.ndim != 1
        or len(d) + 1 != len(t)
        or not np.isfinite(d).all()
        or not np.isfinite(floor)
        or floor < 0
    ):
        raise ValueError("Invalid normalized difference or resolution")
    energy = np.cumsum(d * d)
    ok = stop[energy[stop] > floor * floor * (stop + 1)]
    if len(ok) == 0:
        return None
    coeff = np.zeros_like(d)
    coeff[ok] = 1 / (energy[ok] * len(ok))
    return np.cumsum(coeff[::-1])[::-1]


@dataclass(frozen=True)
class Aligned:
    """One target in common coordinates with only the investigated input varying."""

    t: np.ndarray
    u: np.ndarray
    y: np.ndarray
    group: str = ""


@dataclass(frozen=True)
class Contrasts:
    """Each term acts on all post-initial samples concatenated by event."""

    links: list[dict]
    skipped: list[dict]
    truth: np.ndarray
    pairs: csr_matrix
    full: csr_matrix
    prefix: csr_matrix
    offsets: np.ndarray

    def describe(self, prediction: np.ndarray) -> dict:
        a = np.asarray(prediction, float)
        if a.shape != self.truth.shape or not np.isfinite(a).all():
            raise ValueError("Invalid simulated series")
        residual = a - self.truth
        before = self.pairs @ self.truth
        after = self.pairs @ a

        def value(op):
            v = op @ residual
            return float(v @ v)

        if not self.links:
            return {
                "whole": None,
                "prefix": None,
                "aligned": [],
                "first_gain": [],
            }
        alignment = np.add.reduceat(before * after, self.offsets) > 0
        ratios = []
        for start, end in zip(
            self.offsets, [*self.offsets[1:], len(before)], strict=True
        ):
            local = np.flatnonzero(np.abs(before[start:end]) > FLOOR)
            if local.size:
                i = start + local[0]
                ratios.append(float(after[i] / before[i]))
        return {
            "whole": value(self.full),
            "prefix": value(self.prefix),
            "aligned": alignment.tolist(),
            "first_gain": ratios,
        }


def build(data: list[Aligned]) -> Contrasts:
    """Only contrasts of observed changes are informative. Report other pairs."""
    if not data:
        raise ValueError("Missing fitting records")
    links = []
    skipped = []
    base = [0]
    for row in data:
        ends(row.t)
        if (
            row.u.shape != row.t.shape
            or row.y.shape != row.t.shape
            or not np.isfinite([row.u, row.y]).all()
        ):
            raise ValueError("Unaligned or nonfinite observations")
        base.append(base[-1] + len(row.t) - 1)
    pairs = []
    windows = []
    whole = []
    offsets = []
    count = 0
    for i, j in combinations(range(len(data)), 2):
        a, b = data[i], data[j]
        if a.group != b.group or a.y[0] != b.y[0] or not np.array_equal(a.t, b.t):
            continue
        varied = np.flatnonzero(a.u != b.u)
        if not varied.size:
            continue
        ix = max(int(varied[0]) - 1, 0)
        diff = a.y - b.y
        match = {"a": i, "b": j, "interval": ix}
        if np.max(abs(diff[: ix + 1])) > FLOOR:
            skipped.append({**match, "reason": "prior_difference"})
            continue
        obs = diff[ix + 1 :]
        all_w = weights(obs, a.t[ix:], prefix=False)
        part_w = weights(obs, a.t[ix:], prefix=True)
        if all_w is None or part_w is None:
            skipped.append({**match, "reason": "below_resolution"})
            continue
        links.append(match)
        offsets.append(count)
        count += len(obs)
        windows.append(part_w)
        whole.append(all_w)
        pairs.append(
            np.arange(ix, len(a.t) - 1)[:, None] + np.array([base[i], base[j]])
        )
    idx = np.vstack(pairs).ravel() if pairs else np.array([], int)
    matrix = csr_matrix(
        (np.tile([1.0, -1.0], count), idx, np.arange(0, 2 * count + 1, 2)),
        shape=(count, base[-1]),
    )

    def operator(blocks):
        if not links:
            return matrix.copy()
        return matrix.multiply(
            np.sqrt(np.concatenate(blocks) / len(links))[:, None]
        ).tocsr()

    return Contrasts(
        links,
        skipped,
        np.concatenate([v.y[1:] for v in data]),
        matrix,
        operator(whole),
        operator(windows),
        np.asarray(offsets, int),
    )
