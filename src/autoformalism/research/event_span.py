"""Exact event-space arithmetic for small panels of training trajectories.

Each row is a direction across events. Eliminating a tiny independent direction
could falsely rule out a model with a large gain. Keep the supplied binary
values exact and abstain on unsupported sizes instead of truncating rank.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from math import gcd, lcm
from operator import index, mul

import numpy as np

Row = tuple[int, ...]
Span = tuple[Row, ...]
_MAX_EVENTS = 32
_MAX_BITS = 8192
_MAX_ROWS = 16_384
_MAX_SAMPLES = 262_144


def _size(n: int) -> None:
    if n < 1:
        raise ValueError("Expected at least one event")
    if n > _MAX_EVENTS:
        raise OverflowError("Too many events for exact span analysis")


def _bounded(row: Row) -> Row:
    if any(v.bit_length() > _MAX_BITS for v in row):
        raise OverflowError("Exact span coefficient too large")
    return row


def _primitive(row: Row) -> Row:
    """Clear common factors and orient the first nonzero entry positively."""
    factor = gcd(*row)
    if not factor:
        return row
    if next(x for x in row if x) < 0:
        factor = -factor
    return _bounded(tuple(x // factor for x in row))


def direction(values: Iterable[float]) -> Row:
    """Convert binary64 values into a primitive integer direction."""
    ratios = []
    for i, x in enumerate(values, 1):
        _size(i)
        ratios.append(float(x).as_integer_ratio())
    _size(len(ratios))
    # All binary floating-point denominators are powers of two.
    scale = max(d for _, d in ratios)
    return _primitive(tuple(n * (scale // d) for n, d in ratios))


def _eliminate(row: Row, pivot: Row, j: int) -> Row:
    if not row[j]:
        return row
    common = gcd(row[j], pivot[j])
    a, b = pivot[j] // common, row[j] // common
    return _primitive(tuple(a * x - b * y for x, y in zip(row, pivot, strict=True)))


def basis(rows: Iterable[Row]) -> Span:
    """Canonical reduced basis with positive integer pivots, in pivot order."""
    pivots: dict[int, Row] = {}
    size = None
    for count, raw in enumerate(rows, 1):
        if count > _MAX_ROWS:
            raise OverflowError("Too many candidate directions")
        if size is None:
            size = len(raw)
            _size(size)
        if len(raw) != size:
            raise ValueError("Inconsistent event counts")
        row = _bounded(tuple(map(index, raw)))
        if len(pivots) == size:
            continue
        for j, pivot in pivots.items():
            row = _eliminate(row, pivot, j)
        if not any(row):
            continue
        k = next(i for i, x in enumerate(row) if x)
        row = _primitive(row)
        for j, pivot in pivots.items():
            pivots[j] = _eliminate(pivot, row, k)
        pivots[k] = row
    return tuple(pivots[j] for j in sorted(pivots))


def contrasts(space: Span, size: int) -> Span:
    """Independent primitive null vectors, one positive free entry per row."""
    _size(size)
    if space and len(space[0]) != size:
        raise ValueError("Inconsistent event counts")
    pivots = {next(i for i, v in enumerate(row) if v): row for row in basis(space)}
    result = []
    for j in range(size):
        if j in pivots:
            continue
        # Each pivot row determines one entry of this contrast. Its reduced
        # denominator must divide the free coordinate.
        scale = lcm(*(r[i] // gcd(r[i], r[j]) for i, r in pivots.items()))
        if scale.bit_length() > _MAX_BITS:
            raise OverflowError("Exact contrast too large")
        normal = [0] * size
        normal[j] = scale
        for i, r in pivots.items():
            normal[i] = -(scale * r[j]) // r[i]
        result.append(_bounded(tuple(normal)))
    return tuple(result)


def _orthogonal(rows: Span) -> Span:
    """Integer Gram-Schmidt on independent contrast directions."""
    orthogonal = []
    for v in rows:
        for w, norm in orthogonal:
            dot = sum(map(mul, w, v))
            if dot:
                v = _primitive(
                    tuple(norm * x - dot * y for x, y in zip(v, w, strict=True))
                )
        orthogonal.append((v, sum(x * x for x in v)))
    return tuple(v for v, _ in orthogonal)


def squared_distance(space: Span, observed: np.ndarray) -> Fraction:
    """Sum squared distances of sampled event vectors to the allowed span.

    The caller supplies an events-by-times matrix with the desired samples.
    Orthogonalize the contrasts so that overlapping identities never charge
    the same residual twice. The result is unnormalized.
    """
    y = np.asarray(observed)
    if y.ndim != 2 or y.shape[1] == 0 or y.dtype.kind not in "iuf":
        raise ValueError("Expected a real events-by-times matrix")
    if y.size > _MAX_SAMPLES:
        raise OverflowError("Observation panel too large")
    if not np.isfinite(y).all():
        raise ValueError("Expected finite observations")
    normals = _orthogonal(contrasts(space, y.shape[0]))
    total = Fraction()
    if not normals:
        return total
    # Scale every sample by the same power of two. Rescaling each column
    # separately as for a direction would lose the signal amplitudes.
    ratios = [[float(x).as_integer_ratio() for x in col] for col in y.T]
    scale = max(d for col in ratios for _, d in col)
    columns = [tuple(n * (scale // d) for n, d in col) for col in ratios]
    for w in normals:
        square = sum(sum(map(mul, w, col)) ** 2 for col in columns)
        total += Fraction(square, scale * scale * sum(x * x for x in w))
    return total
