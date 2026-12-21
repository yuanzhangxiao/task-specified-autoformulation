"""Backward coupling, algebraic observations, event restarts and irregular times."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.shape_screen import flow

ca = pytest.importorskip("casadi")


def example():
    x = ca.SX.sym("x", 2)
    u = ca.SX.sym("u", 1)
    p = ca.SX.sym("params", 2)
    a = ca.SX.sym("a", 3)
    y = p[1] * x[1] + a[2]
    f = ca.vertcat(p[0] * u - x[0] - 0.1 * y + a[0], x[0] - 2 * x[1] + a[1])
    fun = ca.Function("f", [x, u, p, a], [f, ca.vertcat(x[0], y), ca.vertcat(x, u)])
    ports = [flow.Port(name, ("u", "w"), (name,)) for name in ("z", "w", "y")]
    return flow.Law(
        fun,
        ["z", "w", "u"],
        ["z", "y"],
        ports,
        np.array([0.4, 0.9]),
        [0, 1],
        [
            flow.Schedule(
                np.array([3.0, -1.0]),
                np.array([[0.0], [1.0], [0.2], [0.1]]),
                np.array([0.3, 0.4, 0.2]),
            ),
            flow.Schedule(
                np.array([2.0, 1.0]),
                np.array([[0.1], [1.0], [1.0]]),
                np.array([0.18, 0.9]),
            ),
        ],
    )


@pytest.mark.parametrize("port", [None, 0, 1, 2])
def test_feedback_ode_exact_discrete_sensitivity(port):
    law = example()
    ref, lev, _ = flow.simulate(law, 3, theta=np.zeros(2))
    slots = flow.slots(law, lev)
    y, d, cut = flow.simulate(law, 3, port, slots)
    assert cut == (5 if port is not None else 0)
    np.testing.assert_allclose(np.vstack(y), np.vstack(ref), atol=2e-15)
    for s, row in zip(law.schedules, y, strict=True):
        np.testing.assert_allclose(row[0], s.start * np.array([1.0, 0.9]))
    h = np.linspace(-0.4, 0.8, d[0].shape[2])

    def at(epsilon):
        return np.vstack(flow.simulate(law, 3, port, slots, theta=epsilon * h)[0])

    np.testing.assert_allclose(
        np.vstack(d) @ h, (at(1e-5) - at(-1e-5)) / 2e-5, atol=1e-8
    )
    old = deepcopy(law)
    old.schedules.pop(0)
    np.testing.assert_allclose(flow.simulate(old, 3, port, slots)[1][0], d[1])


def test_invalid_site_and_no_change():
    law = example()
    with pytest.raises(ValueError, match="varying"):
        flow.simulate(law, 1, 1, {})
    with pytest.raises(ValueError):
        flow.simulate(law, 0)
    with pytest.raises(ValueError, match="dimension"):
        flow.simulate(law, 1, theta=np.zeros(3))
    law.schedules[0].dt[0] = 0.0
    with pytest.raises(ValueError, match="schedule"):
        law.__post_init__()


def test_verify_whole_forecast_at_singular_factor_and_refuse_kink():
    x, u, p, a = [ca.SX.sym(k) for k in ("x", "u", "p", "a")]
    d = ca.fmax(x, 0)
    law = flow.Law(
        ca.Function("smooth", [x, u, p, a], [p - d * ca.sqrt(d) + a, x, u]),
        ["u"],
        ["height"],
        [flow.Port("height", ("u",), ("height",))],
        np.array([0.6]),
        [0],
        [flow.Schedule(np.zeros(1), np.array([[0.0], [1.0]]), np.array([0.1]))],
    )
    value, j, _, meta = flow.sensitivities(law, 2)
    assert meta["method"] == "two_step_differences"
    assert meta["max_scaled_disagreement"] < 1e-4
    assert value[0][1, 0] > 0
    assert 0.09 < j[0][1, 0, 0] < 0.1
    law.point[0] = 0
    law.core = ca.Function("kink", [x, u, p, a], [ca.fabs(p) + a, x, u])
    with pytest.raises(ArithmeticError, match="disagree"):
        flow._differences(law, 2, None, {})
