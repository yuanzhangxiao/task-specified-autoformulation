"""Distances, effective derivatives, timing and ties on sampled curves."""

import numpy as np
import pytest
from scipy.signal import find_peaks

from scripts.peak_envelope.envelope import Arc, Bank, locate


def test_minimum_distance_and_clearance():
    t = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 10.0])
    y = np.array([1.0, 5.0, 7.0, 10.0, 6.0, 6.0, 0.0])
    a = Arc.create(t, y, 0, 3, 6, 1)
    assert a.distance(y) == 0
    assert a.cap[1] == a.cap[4] == 6.0
    assert a.cap[-1] == 0.0
    sample = y.copy()
    sample[4] = 9.0
    sample[3] = 8.0
    sample[-1] = 1.0
    assert a.distance(sample) == 3.0
    z = sample - a.residual(sample)
    np.testing.assert_allclose(a.residual(z), 0.0)
    assert a.clearance(t, 1.0, 3.0) == 2.0
    for _ in range(100):
        z = np.random.default_rng(_).normal(6, 3, len(y))
        z -= a.residual(z)
        z += np.random.default_rng(100 + _).uniform(-1.99, 1.99, len(y))
        px = find_peaks(z, prominence=3.0)[0]
        assert min(abs(t[px] - t[3])) <= 1.0


def test_adjacent_peaks_negative_and_clock_units():
    t = np.arange(11) * 0.5
    y = np.array([0.0, 1.0, 3.0, 8.0, 4.0, 2.0, 4.0, 7.0, 5.0, 3.0, 2.0])
    a = locate(t, y, 3.0)
    assert [(w.index, w.sign) for w in a] == [(3, 1), (5, -1), (7, 1)]
    b = locate(t * 10, -y * 2, 6.0)
    assert [(w.index, -w.sign) for w in b] == [(3, 1), (5, -1), (7, 1)]
    assert all(w.distance(-y * 2) == 0 for w in b)
    assert locate(t, np.cumsum(np.ones(11)), 1.0) == []
    with pytest.raises(ValueError):
        Arc.create(t, y, 0, 2, 8, 1)
    with pytest.raises(ValueError):
        Arc.create(t[::-1], y, 0, 3, 8, 1)


def test_effective_derivative():
    rng = np.random.default_rng(902)
    t = np.linspace(0, 9, 92)
    y = np.sin(t)
    rows = [{"targets": {"Y": x}, "time": t} for x in (y, -y)]
    bank = Bank(rows, "Y", 1.0)
    v = rng.normal(size=(2, t.size, 6))
    v[..., 0] += np.array([y, -y])
    r = bank.block(v)
    for j in range(1, 6):
        hi = v.copy()
        lo = v.copy()
        hi[..., 0] += 1.0e-6 * hi[..., j]
        lo[..., 0] -= 1.0e-6 * lo[..., j]
        deriv = (bank.block(hi)[:, 0] - bank.block(lo)[:, 0]) / 2.0e-6
        np.testing.assert_allclose(deriv, r[:, j], atol=1.0e-8)
    assert len(bank.items) == 6
    v[..., 0] = [y, -y]
    assert np.linalg.norm(bank.block(v)[:, 0]) < 1.0e-10
    with pytest.raises(ValueError):
        Bank([rows[0], dict(rows[1], time=t + 1.0)], "Y", 1.0)
