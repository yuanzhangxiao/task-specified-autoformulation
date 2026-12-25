"""Numerical safeguards for low-dimensional linear graph comparisons.

The exact calculations use the binary64 numbers supplied to the assessor.
They cannot restore precision lost while solving an ODE or whitening data.
"""

from __future__ import annotations

from math import gcd

import numpy as np


def _integers(numbers: np.ndarray) -> list[int]:
    """An exact common power-of-two denominator for a finite binary64 array."""
    ratios = [float(v).as_integer_ratio() for v in numbers.ravel()]
    scale = max((d.bit_length() for _, d in ratios), default=0)
    return [n << (scale - d.bit_length()) for n, d in ratios]


def equal_covariance(a: np.ndarray, b: np.ndarray) -> bool:
    """Test AA' = BB' exactly without constructing n by n covariance matrices."""
    if np.array_equal(a, b):
        return True
    x = np.column_stack((a, b))
    if not x.shape[1]:
        return True
    p = a.shape[1]
    # Fast exact rejection on three marginal variances.
    for i in (0, len(x) // 2, -1):
        row = _integers(x[i])
        if sum(v * v for v in row[:p]) != sum(v * v for v in row[p:]):
            return False
    # Frobenius distance squared = ||A'A||² + ||B'B||² - 2||A'B||².
    # Object array dot products use Python integers, including for small values.
    columns = np.asarray(_integers(x), dtype=object).reshape(x.shape)
    squared = (columns.T @ columns) ** 2
    return bool(
        squared[:p, :p].sum() + squared[p:, p:].sum() == 2 * squared[:p, p:].sum()
    )


def _reduce(matrix: np.ndarray) -> np.ndarray:
    """Fraction-free elimination on the supplied columns, with rescaling.

    A small singular value alone cannot distinguish redundancy from two
    nearly cancelling signals with an unrestricted pair of coefficients.
    """
    basis = []
    for column in matrix.T:
        v = _integers(column)
        for pivot, prior in basis:
            if v[pivot]:
                a, b = prior[pivot], v[pivot]
                v = [a * x - b * y for x, y in zip(v, prior, strict=True)]
                g = gcd(*v)
                if g > 1:
                    v = [x // g for x in v]
        if any(v):
            pivot = max(range(len(v)), key=lambda i: abs(v[i]))
            basis.append((pivot, v))
        if len(basis) == len(column):
            return np.eye(len(column))
    return np.array([[x / v[p] for x in v] for p, v in basis], float).T


def basis(matrix: np.ndarray) -> np.ndarray:
    """Orthonormalize without dropping small directions or keeping null ones."""
    if not np.isfinite(matrix).all():
        raise ArithmeticError("Nonfinite forecast space")
    x = np.asarray(matrix, dtype=float)
    if x.shape[0] == 0 or x.shape[1] == 0:
        return np.empty((x.shape[0], 0))
    # De-duplicate only exact columns here. Scale *after* comparison.
    unique = np.unique(x, axis=1)
    scales = np.max(np.abs(unique), axis=0)
    raw = unique[:, scales > 0]
    if not raw.shape[1]:
        return raw
    u, s, _ = np.linalg.svd(raw / scales[scales > 0], full_matrices=False)
    guard = np.sqrt(np.finfo(float).eps)
    if s[-1] <= guard * s[0]:
        reduced = _reduce(raw)
        u, s, _ = np.linalg.svd(reduced, full_matrices=False)
        if s[-1] <= guard * s[0]:
            raise ArithmeticError("Unreliable projection even after exact reduction")
    return u
