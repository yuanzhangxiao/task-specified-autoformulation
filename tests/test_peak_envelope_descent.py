"""Known optima, dual inequalities and protections against regressions."""

import numpy as np
import pytest

from scripts.peak_envelope.descent import propose, solve


def test_closed_form_and_opposed_gradients():
    box = np.array([[-10.0], [10.0]])
    p = np.zeros(1)
    a = np.array([[-1.0, 1.0]])
    b = np.array([[-2.0, 1.0]])
    # min max((p-1)^2,(p/2-1)^2) attained at p=4/3
    q = propose([a, b], p, box, 4.0)
    assert abs(q.direction[0] - 4 / 3) < 1.0e-5
    assert q.lower <= 1 / 9 + 1.0e-9
    assert q.worst == pytest.approx(1 / 9, abs=1.0e-6)
    assert q.slope < 0
    stop = propose([a, -b * np.array([1.0, -1.0])], p, box, 1.0)
    assert stop.worst == pytest.approx(1.0)
    fixed = propose([a, b], p, np.array([[-2.0], [0.0]]), 4.0)
    assert fixed.worst == pytest.approx(1.0)


def test_dual_sandwich():
    rng = np.random.default_rng(11)
    for _ in range(18):
        box = np.array([[-0.5] * 3, [0.5] * 3])
        xs = [rng.normal(size=(9, 4)) for _ in range(5)]
        step = propose(xs, np.zeros(3), box, 100.0)
        assert step.lower <= step.worst + 1.0e-8 and step.worst <= 1.0 + 1.0e-9
        for v in rng.uniform(*box, size=(25, 3)):
            exact = max(
                np.linalg.norm(z @ np.r_[1.0, v]) ** 2 / (z[:, 0] @ z[:, 0]) for z in xs
            )
            assert step.lower <= exact + 1.0e-8


def test_real_progress_and_budget():
    def residual(p):
        return [
            np.array([[np.exp(2.0 * p[0]) - v, 2.0 * np.exp(2.0 * p[0])]])
            for v in (4.0, 6.0)
        ]

    run = solve(residual, [0.0], np.array([[-8.0], [5.0]]), 30)
    assert run["calls"] <= 30
    assert run["steps"]
    assert all(w["realized"] < 1.0 for w in run["steps"])
    assert np.all(np.diff([v["losses"] for v in run["steps"]], axis=0) < 0.0)
    with pytest.raises(ValueError):
        solve(residual, [3.0], np.array([[-1.0], [1.0]]), 3)
    with pytest.raises(ValueError):
        solve(residual, [0.0], np.array([[-1.0], [1.0]]), 0)
