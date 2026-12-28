import numpy as np
import pytest
from scipy.stats import ncx2

from scripts.physical_evidence import testing
from scripts.physical_evidence.geometry import Instrument, Panel, Policy, Space

RULE = Policy(0.2, 0.05, 0.95)
X = np.arange(-3, 4, dtype=float)
PANEL = Panel((Space.affine("target", X), Space.affine("proxy", X**2)))


def test_geometry_with_bias_nearest_bad_mean_and_deficient_design():
    assert not PANEL.blockage
    assert PANEL.spaces[0].rank == 2
    assert Space.affine("flat", np.ones(4)).rank == 1
    for y in [X, X * 0.11, X + 0.13 * np.sin(X), X**2, X * 0]:
        for b in (0.0, 0.02):
            rule = Policy(0.2, 0.05, 0.95, b)
            before = PANEL.margins(PANEL.distances(y), rule)[0]
            point = PANEL.nearest_failure(y, rule)
            after = PANEL.margins(PANEL.distances(point), rule)[0]
            assert after == pytest.approx(min(before, 0), abs=1e-12)
            assert np.sqrt(np.mean((point - y) ** 2)) == pytest.approx(max(before, 0))
    with pytest.raises(ValueError, match="unseparated"):
        Panel(
            (PANEL.spaces[0], Space.affine("other", -2 * X + 10))
        ).require_separation()
    assert Panel((Space.affine("many", np.eye(7)), PANEL.spaces[1])).blockage
    assert Panel((PANEL.spaces[0], Space.affine("many", np.eye(7)))).blockage


def test_known_average_scale():
    assert Instrument(0.3).effective(9) == pytest.approx(0.1)
    assert Instrument(0.3, 1).effective(900) == 0.3
    assert Instrument(1, 0.5).effective(2) == np.sqrt(0.75)
    for bad in (True, 1.2, 0, -1):
        with pytest.raises(ValueError):
            Instrument(1).effective(bad)
    for bad in (np.inf, np.nan, 0.0, -1.0):
        with pytest.raises(ValueError):
            Instrument(bad)
        with pytest.raises(ValueError):
            Policy(bad, 0.05, 0.9)
    with pytest.raises(ValueError):
        Policy(0.1, 0.05, 0.9, 0.1)
    with pytest.raises(ValueError):
        PANEL.distances([1, np.nan])


def test_noncentral_cutoffs_and_open_tolerance_window():
    y = X + 0.03 * np.sin(X)
    p = testing.p_values(PANEL, PANEL.distances(y), 0.1, RULE)[0]
    w = testing.tolerance_window(PANEL, y, 0.1, RULE)
    assert max(p) < RULE.alpha
    assert w.nonempty and w.above < RULE.tolerance < w.below
    # Invert at a vector with nonzero observed residuals.
    z = X + 0.15 * np.sin(X)
    w = testing.tolerance_window(PANEL, z, 0.1, RULE)
    for index, level in enumerate([w.above, w.below]):
        r = Policy(level, RULE.alpha, RULE.threshold)
        assert testing.p_values(PANEL, PANEL.distances(z), 0.1, r)[0, index] == (
            pytest.approx(0.025, abs=1e-9)
        )


def test_boundary_and_joint_power():
    for d in (np.array([0.2, 1.0]), np.array([0.0, 0.2])):
        p = testing.test_power(PANEL, d, 0.15, RULE)
        assert p.upper == pytest.approx(RULE.alpha)
    p = testing.test_power(PANEL, np.array([0.0, 1.0]), 0.15, RULE)
    expected = ncx2.cdf(ncx2.ppf(0.05, 5, 7 * (0.2 / 0.15) ** 2), 5, 0)
    assert p.lower <= p.upper == pytest.approx(expected)
    assert 0 < p.lower < 1
    assert testing.tails(1, 1, 1e10, upper=True) == 1
    with pytest.raises(ArithmeticError):
        testing.tails(1e10, 1, 1e10, upper=True)
