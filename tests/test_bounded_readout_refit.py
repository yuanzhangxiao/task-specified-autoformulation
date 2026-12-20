"""Compare profiled derivatives and trajectories to direct integration."""

import numpy as np
import pytest

from scripts.bounded_readout import refit
from scripts.orion_feedback.data import Event


def events():
    return [
        Event(t, np.sin(t * f), 0.45 * np.cos(t + f))
        for t, f in [(np.linspace(0, 5, 45), 1.0), (np.linspace(0, 7, 48), 1.75)]
    ]


@pytest.mark.parametrize("key", refit.FAMILIES)
@pytest.mark.parametrize("arm", refit.ARMS)
def test_profiled_ode(key, arm):
    pytest.importorskip("casadi")
    f = refit.FAMILIES[key]
    x = f.search.initial(1.5, 1.0, 0.5)
    data = events()
    sim = f.search.Shooting(data, 1)
    problem = refit.Objective(f, data, sim, x, arm)
    val = x[problem.free]
    step = problem.evaluate(val)
    level = sim.evaluate(step.parameters)[0] - sim.y
    np.testing.assert_allclose(step.residual[: len(level)], sim.w * level, atol=1.0e-11)
    d = step.parameters[1]
    assert d == x[1]
    if refit.ARMS[arm][0]:
        lo, hi = problem.drive.limits
        b, a = step.parameters[problem.ro]
        assert b - a <= lo + 1.0e-10 and b + a >= hi - 1.0e-10
    if refit.ARMS[arm][1]:
        a = 0
        drive = []
        for e in data:
            b = a + len(e.t) - 1
            drive.extend(refit.bounds.rates(e.t, np.r_[0.0, level[a:b]], d))
            a = b
        np.testing.assert_allclose(
            step.residual[len(level) :],
            sim.w * drive * problem.rate_weight,
            atol=1.0e-10,
        )
    for j in (0, 2, 9, 12, 16):
        delta = np.eye(len(val))[j] * 1.0e-6
        actual = (
            problem.evaluate(val + delta).residual
            - problem.evaluate(val - delta).residual
        ) / 2.0e-6
        np.testing.assert_allclose(step.jacobian[:, j], actual, atol=1.0e-6)
    run = problem.solve(5)
    assert run["nfev"] <= 5
    assert run["objective"] <= run["start_objective"] + 1.0e-9


def test_drive_boundary_and_shape():
    data = events()
    op = refit.Drive(data, 0.0)
    vec = np.ones((sum(len(e.t) - 1 for e in data), 1))
    assert np.flatnonzero(op(vec).ravel()).tolist() == [0, len(data[0].t) - 1]
    with pytest.raises(ValueError):
        op(vec[:-1])


def test_wrong_family():
    with pytest.raises(ValueError):
        refit.point(refit.cubic, {"protocol": "bogus"})
