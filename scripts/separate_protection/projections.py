"""Orthogonal training decompositions and single-input comparisons.

The last dimension packs the value followed by its parameter derivatives.
After squaring it holds the value and HALF its gradient. Keep post-start
samples only, in target SD units. Every event receives equal weight.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scripts.information_revision.intervals import Intervals


def square(packed: np.ndarray) -> np.ndarray:
    """Pack x² with x times dx. The same layout works without derivatives."""
    return packed[..., :1] * packed


def starts(sizes: np.ndarray) -> np.ndarray:
    return np.r_[0, sizes.cumsum()[:-1]]


def mean_rows(x: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """One equal-time mean per consecutive segment of the leading dimension."""
    if min(lengths, default=0) < 1 or sum(lengths) != len(x):
        raise ValueError("Empty or misaligned segment")
    return np.add.reduceat(x, starts(lengths), axis=0) / lengths.reshape(
        (-1,) + (1,) * (x.ndim - 1)
    )


def _groups(t, *, match: bool) -> list[list[int]]:
    by = defaultdict(list)
    for i, r in enumerate(t.rows):
        key = (tuple(r["time"]),)
        if match:
            key += (
                tuple(r["targets"][t.brief.keys[y]][0] for y in t.brief.y),
                tuple(sorted(r["covariates"].items())),
            )
        by[key].append(i)
    return list(by.values())


@dataclass(frozen=True)
class Means:
    """Gather equal-clock samples. No interpolation or imputed treatments."""

    order: np.ndarray
    lengths: np.ndarray
    restore: np.ndarray

    @classmethod
    def build(cls, groups: list[list[int]], sizes: np.ndarray) -> Means:
        cells = np.split(np.arange(sum(sizes)), sizes.cumsum()[:-1])
        columns = [
            col for group in groups for col in np.stack([cells[i] for i in group]).T
        ]
        order = np.concatenate(columns)
        lengths = np.array(list(map(len, columns)))
        if not np.array_equal(np.sort(order), np.arange(sum(sizes))):
            raise ValueError("Not an event partition")
        index = np.repeat(np.arange(len(columns)), lengths)[order.argsort()]
        return cls(order, lengths, index)

    def apply(self, packed: np.ndarray) -> np.ndarray:
        return mean_rows(packed[self.order], self.lengths)[self.restore]


@dataclass(frozen=True)
class Axis:
    """All exact one-input changes, including quiet outputs, over the full clock."""

    role: str
    pairs: tuple[tuple[int, int], ...]
    left: np.ndarray
    right: np.ndarray
    lengths: np.ndarray

    @classmethod
    def build(cls, ev: Intervals, groups, sizes: np.ndarray) -> list[Axis]:
        history = [
            {k: tuple(v) for k, v in (r["inputs"] | r["auxiliaries"]).items()}
            for r in ev.t.rows
        ]
        by = defaultdict(list)
        for group in groups:
            for a, b in combinations(group, 2):
                changed = [
                    role
                    for role in ev.roles
                    if history[a][ev.t.brief.keys[role]]
                    != history[b][ev.t.brief.keys[role]]
                ]
                if len(changed) == 1:
                    by[changed[0]].append((a, b))
        cells = np.split(np.arange(sum(sizes)), sizes.cumsum()[:-1])
        return [
            cls(
                role,
                tuple(pairs),
                np.concatenate([cells[a] for a, _ in pairs]),
                np.concatenate([cells[b] for _, b in pairs]),
                np.array([sizes[a] for a, _ in pairs]),
            )
            for role, pairs in sorted(by.items())
        ]

    def errors(self, x: np.ndarray) -> np.ndarray:
        return mean_rows(square(x[self.left] - x[self.right]), self.lengths)


class Layout:
    """Common mean and response subspaces for arbitrary numbers of outputs."""

    def __init__(self, ev: Intervals):
        t = ev.t
        self.sizes = t.data.mesh.batch.sizes
        self.shape = t.data.reference.shape
        self.y = tuple(t.brief.y)
        if (
            self.shape != (len(self.y), sum(self.sizes))
            or np.any(self.sizes < 1)
            or list(self.sizes) != [len(r["time"]) - 1 for r in t.rows]
        ):
            raise ValueError("Inconsistent event layout")
        groups = _groups(t, match=True)
        self.all = Means.build(_groups(t, match=False), self.sizes)
        self.prepared = Means.build(groups, self.sizes)
        self.axes = Axis.build(ev, groups, self.sizes)
        self.weights = np.repeat(1.0 / (len(t.rows) * self.sizes), self.sizes)

    def scores(self, packed: np.ndarray):
        """Yield scalar blocks, then finer blocks for outputs and individual cells."""
        if packed.ndim != 3 or packed.shape[:2] != self.shape:
            raise ValueError("Expected one value and optional derivatives at each knot")
        data = packed.swapaxes(0, 1)
        cells = mean_rows(square(data), self.sizes)
        totals = cells.mean(axis=0)
        yield "nmse", totals.mean(axis=0, keepdims=True)
        yield "event", cells.reshape((-1, packed.shape[-1]))
        for prefix, means in (("clock", self.all), ("start", self.prepared)):
            shared = means.apply(data)
            common, variation = (
                np.einsum("i,ijk->jk", self.weights, square(values))
                for values in (shared, data - shared)
            )
            if not np.allclose(
                (common + variation)[:, 0], totals[:, 0], rtol=1e-10, atol=1e-14
            ):
                raise ArithmeticError("Within/between identity failed")
            yield prefix + "_mean", common
            yield prefix + "_variation", variation
        for axis in self.axes:
            table = axis.errors(data)
            yield "axis_" + axis.role, table.mean(axis=0)
            yield "match_" + axis.role, table.reshape((-1, packed.shape[-1]))
