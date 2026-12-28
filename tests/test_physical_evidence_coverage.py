import math

import numpy as np
import pytest

from scripts.physical_evidence import coverage
from scripts.physical_evidence.geometry import Panel, Policy, Space


def test_counting_bound_and_distinct_sites():
    assert coverage.necessary_sites(7212, 0.05 / 9, 0.9) == 7168
    for k in (1, 2, 11, 25):
        m = coverage.necessary_sites(25, 0.05, 0.9, k)
        assert 0.9 * math.comb(25 - m, k) <= 0.05 * math.comb(25, k)
        assert 0.9 * math.comb(26 - m, k) > 0.05 * math.comb(25, k)
    with pytest.raises(ValueError):
        coverage.necessary_sites(2, 0.1, 0.1)


def test_interpolation_bound_is_exact_for_quadratic_residuals():
    times = [np.array([0.0, 0.1, 0.2, 0.4, 0.8, 1.0]), np.array([-5.0, 0.2, 1.5, 7.0])]
    x = np.hstack(times)
    ref = np.cos(x)
    y = ref + x**2
    g = coverage.grid(times, 2)
    assert coverage.curvature(times, y - ref) == pytest.approx(2.0)
    pred = g.extend(ref, y[g.measured])
    rms = np.sqrt(np.mean((y - pred) ** 2))
    assert g.radius(2.0, 0, 0.05) == pytest.approx(rms)
    assert {0, 5, 6, 9} <= set(g.measured.tolist())
    noise = np.random.default_rng(22).normal(size=len(g.measured))
    diff = g.extend(ref, y[g.measured] + noise) - pred
    assert np.sqrt(np.mean(diff**2)) <= g.inflation * np.linalg.norm(noise)


def test_unobserved_excursion_cannot_be_excluded_by_endpoints():
    t = np.linspace(0, 1, 101)
    y = t - 5 * t * (t - 1)
    g = coverage.grid([t], 1)
    panel = Panel((Space.affine("a", t), Space.affine("b", np.square(t))))
    rule = Policy(0.05, 0.05, 0.95)
    args = panel, t, y[g.measured], rule
    assert g.assess(*args, cap=0, sd=0)["status"] == "inside"
    cap = coverage.curvature([t], y - t)
    assert g.assess(*args, cap=cap, sd=0)["status"] == "unresolved"
    dense = coverage.grid([t], 16)
    assert (
        dense.assess(panel, t, y[dense.measured], rule, cap=cap, sd=0)["status"]
        == "outside_target"
    )
    with pytest.raises(ValueError):
        coverage.grid([t[::-1]], 2)
    with pytest.raises(ValueError):
        g.extend(t, y)
