"""Check the safe operation boundary and conservation in the graph adapters."""

import casadi as ca
import numpy as np
import pytest

from scripts.coupled_revision import numeric, operators, system
from scripts.shape_screen import flow


def term(op="tanh(T)", j=0):
    return {
        "operation": op,
        "port": j,
        "axes": [[0, 0.0, 2.0], [0, 0.0, 2.0]],
        "template": "A*X",
        "settings": [1.5],
        "radius": 4.0,
    }


def transport() -> system.System:
    x, u, p, e = [ca.SX.sym(k, n) for k, n in zip("xupe", [2, 1, 2, 1], strict=True)]
    flux = p[0] * (1 + e[0]) * x[0]
    core = ca.Function(
        "transport", [x, u, p, e], [ca.vertcat(u[0] - flux, flux), x, ca.vertcat(x, u)]
    )
    law = flow.Law(
        core,
        ["x", "y", "u"],
        ["x", "y"],
        [flow.Port("gain", ("x",), ("x", "y"), "coefficient")],
        np.array([0.5, 3.0]),
        [0],
        [
            flow.Schedule(
                np.array([3.0, 0.0]),
                np.array([[1.0], [2.0], [0.5]]),
                np.array([0.5, 0.75]),
            )
        ],
    )
    return system.System(law, np.zeros(2), np.array([100.0, 100.0]))


@pytest.mark.parametrize(
    "op",
    [
        "T",
        "atan",
        "log(1+T**2)",
        "erf(T)",
        "asinh(T)",
        "sigmoid(T)",
        "(1+T**2)**(-0.5)",
        "tanh(sin(T))",
    ],
)
def test_restricted_matches_sample_path(op):
    q = term(op)
    x = ca.SX.sym("x")
    f = ca.Function("converted", [x], [operators.symbolic(q, x, x)])
    data = np.linspace(-1, 1, 31)
    np.testing.assert_allclose(
        f(data).full().ravel(), operators.numerical(q, data, data), atol=1e-12
    )


@pytest.mark.parametrize(
    "op",
    [
        "os.system(T)",
        "X+1",
        "1/(T-0.05)",
        "sqrt(T)",
        "exp(exp(20*T))",
        "T**0.5",
        "atanh(T)",
        "T; 0",
        "1/(T**2)",
    ],
)
def test_rejects_unsafe_continuous_graph(op):
    with pytest.raises(ValueError):
        operators.checked(op, "A*X", (1.5,))


def test_tied_coefficient_cannot_reverse_or_break_conservation():
    team = transport()
    m = {"point": [0.5, 3.0, -16.0], "terms": [term("T**2")]}
    assert team.preserves(m)
    core = system.field(team.law, m["terms"])
    dx = core([3.0, 1.0], [2.0], m["point"], [0])[0].full().ravel()
    assert dx.sum() == pytest.approx(2.0)
    assert 0.0 < dx[1] < 1.5
    assert team.ranges(m)[1] == 0.0
    for point in ([0.5, 1.0, -4.0], [-0.5, 3.0, -4.0], [0.5, 3.0, -18.0]):
        with pytest.raises(ValueError):
            team.check({**m, "point": point})
    with pytest.raises(ValueError):
        team.check({**m, "terms": [{**term(), "axes": [[2, 0.0, 1.0], [0, 0.0, 1.0]]}]})


def test_rate_readout_and_reset_jacobians():
    team = transport()
    team.law.schedules.append(
        flow.Schedule(np.array([4.0, 2.0]), np.array([[0.5], [3.0]]), np.array([0.25]))
    )
    m = {"point": [0.5, 3.0, 0.4], "terms": [term("atan(T)")]}
    law = numeric.bundle(team, m)
    coords = [0, 2]
    steps = team.ranges(m)[coords]
    evaluate = numeric.Engine(law, 3, coords, steps)
    z = np.array([0.1, -0.08])
    y, j = evaluate(z)
    recomputed, derivatives = numeric.slopes(
        lambda v: numeric.replay(team, system.shift(m, coords, steps, v), 3).y, z
    )
    np.testing.assert_allclose(recomputed, y, atol=1e-12)
    np.testing.assert_allclose(j, derivatives, atol=1e-8)
    np.testing.assert_allclose(y[[0, 3]], [[3.0, 0.0], [4.0, 2.0]])
    np.testing.assert_array_equal(j[[0, 3]], np.zeros((2, 2, 2)))
    with pytest.raises(ArithmeticError):
        evaluate([1.01, 0.0])


def test_fallback_accepts_differentiable_curve_and_rejects_real_kink():
    x = ca.SX.sym("x")
    p = ca.SX.sym("p")
    v = ca.fmax(x, 0)
    u = ca.SX.sym("u")
    core = ca.Function(
        "kink", [x, u, p, ca.SX.sym("e", 0)], [-v * ca.sqrt(v) + p * u, x, x]
    )
    law = flow.Law(
        core,
        ["x"],
        ["x"],
        [],
        np.array([0.5]),
        [0],
        [flow.Schedule(np.zeros(1), np.ones((2, 1)), np.array([0.5]))],
    )
    e = numeric.Engine(law, 4, [0], np.array([0.2]))
    y, j = e()
    assert e.jacobian_errors == 1 and e.forward.calls == 5
    assert y[-1, 0] > 0 and j[-1, 0, 0] > 0
    with pytest.raises(ArithmeticError, match="disagree"):
        numeric.slopes(lambda v: np.abs(v), np.zeros(1))


def test_long_sequence_crosses_chunk_boundary():
    t = transport()
    t.law.schedules = [
        flow.Schedule(np.array([3.0, 0.0]), np.ones((1073, 1)), np.full(1072, 0.02))
    ]
    out = numeric.replay(t, t.initial(), 2)
    raw, levels, _ = flow.simulate(t.law, 2, theta=np.zeros(1))
    np.testing.assert_allclose(out.y, raw[0])
    np.testing.assert_allclose(out.levels, levels[0])
