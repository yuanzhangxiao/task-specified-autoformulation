"""Check exact dose enclosures against independent continuous-time solutions."""

from fractions import Fraction

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.research import insulin_dose_bound as dose


def _kernel(x: float, driver: np.ndarray) -> np.ndarray:
    """Rescaled scalar convolution for a continuous linear interpolant."""
    k = -np.log(x)
    y = lsim(
        ([[-k]], [[1]], [[1]], [[0]]), driver, np.arange(len(driver), dtype=float)
    )[1]
    scale = (k / (1 - x)) ** 2 if x < 1 else 1
    return y * scale


@pytest.mark.parametrize("box", [(0.875, 0.91, 0.93, 1.0), (0.985, 0.988, 0.98, 0.99)])
def test_corner_enclosure_includes_knot_interpolation_and_distinct_rates(box):
    u = np.array([0, 1, 2, 3, 1, 0, 0, 0, 2, 0, 0])
    bounds = dose._limits(
        tuple(map(int, u)), *[dose._round(v, i % 2 == 1) for i, v in enumerate(box)]
    )
    lo, hi, low, high = np.asarray(bounds, dtype=float) / dose._SCALE
    for x in np.linspace(*box[:2], 4):
        for y in np.linspace(*box[2:], 4):
            if abs(x - y) < 1e-5:
                continue
            one = _kernel(x, u)
            two = (one - _kernel(y, u)) / (x - y)
            assert (lo <= one + 1.0e-9).all() and (one <= hi + 1.0e-9).all()
            assert (low <= two + 1.0e-9).all() and (two <= high + 1.0e-9).all()


def test_equal_poles_at_one_use_divided_difference_including_initial_half_hat():
    # At x=y=1 the second column has current coefficient -1/3 and
    # the j-knot-old hat has coefficient j-1. Both are exact fractions.
    s = dose._SCALE
    u = (0, 1, 0, 1, 0)
    a, b, c, d = dose._limits(u, s, s, s, s)
    for j in range(len(u)):
        first = sum(u[:j]) + Fraction(u[j], 2)
        second = sum((j - i - 1) * u[i] for i in range(j)) - Fraction(u[j], 3)
        assert a[j] <= s * first <= b[j]
        assert c[j] <= s * second <= d[j]


@pytest.mark.parametrize(
    "x,y", [(0.91, 0.98), (0.95, 0.95), (0.98, 0.98000001), (1.0, 1.0)]
)
def test_representable_cascade_never_excluded(x, y):
    t = np.arange(81, dtype=float)
    u = np.zeros_like(t)
    u[2:6] = 3
    u[20:25] = 0.7
    system = ([[np.log(x), 1], [0, np.log(y)]], [[1], [-0.1]], [[1, 0]], [[0]])
    obs = lsim(system, u, t)[1]
    check = dose.DoseBound(obs, u, 1e-8)
    assert not check.excludes(x, x, y, y)
    assert not check.excludes(0.875, 1, 0.875, 1)


def test_excludes_whole_box_but_keeps_feasible_rates_and_ignores_predose_samples():
    u = np.zeros(101)
    u[4:20] = 1
    obs = _kernel(0.5, u)
    obs[:4] = 1e30
    check = dose.DoseBound(obs, u, 0.5)
    assert check.excludes(0.98, 0.981, 0.987, 0.988)
    # With only a single active sample at the end, a gain can fit it.
    unresolved = dose.DoseBound([1, 0, 1], [0, 0, 1])
    assert not unresolved.excludes(0.9, 1, 0.9, 1)


def test_input_and_pole_checks():
    for obs, u in [
        ([0, 1], [0, 1, 0]),
        ([0, 0, 0], [0, 1, 0]),
        ([1, 0, 0], [0, 1, 0]),
        ([0, 1, 1], [1, 0, 0]),
        ([0, 1, 1], [0, 0, 0]),
        ([0, 1, 1], [0, -1, 0]),
        ([0, np.inf, 1], [0, 1, 0]),
    ]:
        with pytest.raises(ValueError):
            dose.DoseBound(obs, u)
    args = ([0, 1, 2], [0, 1, 0])
    with pytest.raises(ValueError):
        dose.DoseBound(*args, np.nan)
    d = dose.DoseBound(*args)
    for box in [(0.0, 1.0, 0.9, 0.9), (0.9, 0.9, 0.9, 1.01), (0.95, 0.91, 0.9, 0.9)]:
        with pytest.raises(ValueError, match="pole"):
            d.excludes(*box)
