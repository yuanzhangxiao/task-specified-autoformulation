"""The forecast graph stays causal, with slopes matching numerical differences."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.automatic_graphs import ports, rollout
from tests.test_automatic_graphs_ports import sample

pytest.importorskip("casadi")


@pytest.mark.parametrize(
    "g",
    [
        ports.Graph((1,), (0,), (0,), None, None, "depletion", True),
        ports.Graph((0, 1), (), (1,), 2, None, "modulated"),
        ports.Graph((0,), (1,), (), None, 2, "linear"),
    ],
)
def test_reset_tangent_and_no_hidden_future(g):
    c, r = sample()
    d = ports.design(c, r)
    e = [inputs(row) for row in r]
    fn = rollout.operator(g, d, e, 3, True)
    x = np.repeat(0.3, len(g.parameters()))
    y, j = fn(x)
    test = np.column_stack(
        [
            (fn(x + shift)[0] - fn(x - shift)[0]) / 2e-6
            for shift in np.eye(len(x)) * 1e-6
        ]
    )
    assert j == pytest.approx(test, rel=1e-5, abs=1e-8)
    assert y[:2] == pytest.approx(rollout.operator(g, d, e[:1], 3, False)(x)[0])
    h, u, y0 = ports.arrays(d, e[0])
    p = dict.fromkeys(g.parameters(), 0.3)
    z = ports.initial(g, p, y0)
    for i, dt in enumerate(h):
        # Independently integrate the NumPy RHS on the same steps.
        for k in range(3):
            v = u[i] + (u[i + 1] - u[i]) * k / 3
            step = dt / 3.0
            du = (u[i + 1] - u[i]) / 3
            a = ports.rhs(g, p, z, v)
            b = ports.rhs(g, p, z + a * step / 2, v + du / 2)
            cc = ports.rhs(g, p, z + b * step / 2, v + du / 2)
            end = ports.rhs(g, p, z + cc * step, v + du)
            z += step / 6.0 * (a + 2 * b + 2 * cc + end)
        assert y[i] == pytest.approx(z[0], abs=2e-14)
    e[0]["inputs"]["a"][-1] += 40.0
    assert rollout.operator(g, d, e, 3, False)(x)[0][0] == pytest.approx(y[0])
    with pytest.raises(ValueError):
        rollout.operator(g, d, r, 3, False)
