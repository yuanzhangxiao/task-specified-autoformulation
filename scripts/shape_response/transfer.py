"""The causal linear response to a motion of the observed state coordinates."""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from . import affine


def kernel(
    m: dict, h: float, n: int, scales: dict
) -> list[tuple[int, int, np.ndarray]]:
    """Impulse responses for linearly interpolated shape functions at the knots.

    For response R(0)=0, w' = A w + B R yields
    w[k+1] = D w[k] + L R[k] + H R[k+1]. Hence the causal kernel has
    blocks H, (L+DH), D(L+DH), ... before projection onto observed states.
    """
    if n < 2 or h <= 0.0:
        raise ValueError("Need a nontrivial grid")
    a, b, c = affine.transfer(m)
    d, left, right = affine.transition(a, h)
    value = right @ b
    pulse = [c @ value]
    value = left @ b + d @ value
    for _ in range(1, n):
        pulse.append(c @ value)
        value = d @ value
    series = np.array(pulse)
    sigma = np.array([scales[k] for k in m["targets"]])
    kernels = series * sigma[None, None, :] / sigma[None, :, None]
    return [
        (i, j, kernels[:, i, j])
        for i in range(len(sigma))
        for j in range(len(sigma))
        if np.any(kernels[:, i, j])
    ]


class Effect:
    """Apply a known impulse response to every candidate wave in one pass."""

    def __init__(self, m: dict, h: float, n: int, scales: dict):
        self.size = n
        self.dim = len(scales)
        self.length = next_fast_len(2 * n - 1)
        self.kernels = [
            (i, j, rfft(f, self.length)) for i, j, f in kernel(m, h, n, scales)
        ]

    def design(self, shapes: np.ndarray):
        """Output [trajectory, time, output, coefficient], for zero-start shapes."""
        b, n, k = shapes.shape
        if n != self.size or np.any(shapes[:, 0, :]):
            raise ValueError("The new input responses must start at zero")
        out = np.zeros((b, n, self.dim, self.dim, k))
        for i in range(self.dim):
            out[:, :, i, i] = shapes
        if self.kernels:
            fft = rfft(shapes, self.length, axis=1)
            for i, j, g in self.kernels:
                out[:, :, i, j] += irfft(fft * g[None, :, None], self.length, axis=1)[
                    :, :n
                ]
        out[:, 0] = 0.0
        return out.reshape(b, n, self.dim, self.dim * k)


def propagate(m: dict, time: np.ndarray, waves: np.ndarray) -> np.ndarray:
    """Independent causal transition recurrence, also handling irregular requests."""
    if len(time) != len(waves) or np.any(waves[0]) or not np.all(np.diff(time) > 0.0):
        raise ValueError("Unaligned or non-causal shape functions")
    a, b, c = affine.transfer(m)
    v = np.zeros(len(a))
    out = np.zeros_like(waves, dtype=float)
    cache = {}
    for i, h in enumerate(np.diff(time)):
        if h not in cache:
            d, lt, rt = affine.transition(a, h)
            cache[h] = d, lt @ b, rt @ b
        d, left, right = cache[h]
        v = d @ v + left @ waves[i] + right @ waves[i + 1]
        out[i + 1] = waves[i + 1] + c @ v
    return out
