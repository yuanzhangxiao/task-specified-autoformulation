import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.physical_evidence import worlds


def test_known_mean_minima_and_alias():
    w = np.full(3, 1 / 3)
    info = worlds.log_critical(0.95, 0.5, 0.90)
    assert info == pytest.approx(16.20758)
    assert worlds.measurement_count(97 / 64, info) == 11
    assert worlds.measurement_count(0.5, info) == 33
    assert worlds.measurement_count(0.5, info, 0.1) is None
    assert worlds.measurement_count(0.0, info) is None
    m = np.diag([1.0, 0.0])
    assert worlds.ceiling(m, w) == 0.5
    assert worlds.three_power(m, w, 0.95) == 0
    assert 0 < worlds.three_power(m, w, 0.4) < 1


def test_correlated_power_by_direct_whitened_simulation():
    a = worlds.Action(
        1,
        np.array([[1.0, 2.0], [-1.0, 2.0], [0.0, -2.0]]),
        np.array([[2.0, -0.3], [-0.3, 3.0]]),
    )
    g = a.gram()
    w = np.array([0.45, 0.4, 0.15])
    rng = np.random.default_rng(1234)
    for h in (0, 1, 2):
        actual = worlds.three_power(g, w, 0.8, truth=h)
        lo, hi = worlds.joint_power(g, w, 0.8, truth=h)
        assert lo <= actual <= hi
        y = rng.multivariate_normal(a.predictions[h], a.covariance, size=40000)
        ell = np.column_stack(
            [-0.5 * (a.whiten(y - v) ** 2).sum(axis=1) for v in a.predictions]
        )
        ll = ell + np.log(w)
        estimate = np.mean(ll[:, 0] - logsumexp(ll, axis=1) >= np.log(0.8))
        assert actual == pytest.approx(estimate, abs=0.008)


def test_design_and_omitted_mechanism():
    a = worlds.Action(
        2, np.array([[0.5, 0.75], [0.375, 15 / 32], [0.5, 0.75]]), np.eye(2) / 16
    )
    b = worlds.Action(2, np.array([[0.25], [0.25], [0.0]]), np.array([[0.125]]))
    w = np.full(3, 1 / 3)
    assert worlds.allocate([a], w, 0.95, 0.9, 200)["ceiling"] == 0.5
    out = worlds.allocate([a, b], w, 0.95, 0.9, 108)
    assert out["necessary_cost"] == out["sufficient_cost"] == 108
    assert len(out["first_allocations"]) == 5
    assert {tuple(x["counts"]) for x in out["first_allocations"]} == {
        (15, 39),
        (16, 38),
        (17, 37),
        (18, 36),
        (19, 35),
    }
    opt = max(out["first_allocations"], key=lambda x: x["lower"])
    assert opt["counts"] == (17, 37)
    assert opt["lower"] == pytest.approx(0.9044, abs=5e-5)
    # Strong relative preference even when every world misses.
    bad = worlds.relative_assessment(
        [(a, np.array([5.0, 5.0])), (b, np.array([10.0]))], w, 0.95, 0.05, 0.01
    )
    assert bad["relative"][0] > 0.99 and not bad["conditional_preference"]


def test_general_bounds_and_costs_for_more_worlds():
    a = worlds.Action(3, np.array([[1.0], [0.0], [-1.0], [-2.0]]), np.eye(1))
    w = np.full(4, 0.25)
    out = worlds.allocate([a], w, 0.95, 0.90, 120)
    assert out["necessary_cost"] <= out["sufficient_cost"]
    assert out["sufficient_cost"] % 3 == 0
    assert out["first_allocations"][0]["lower"] > 0.90
    with pytest.raises(ValueError):
        worlds.allocate([a], w[:3], 0.95, 0.90, 120)
    with pytest.raises(ValueError):
        worlds.three_power(np.ones((2, 2)), np.full(3, 1 / 3), 0.95)
