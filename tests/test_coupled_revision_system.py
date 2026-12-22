"""Check the safe operation boundary and conservation in the graph adapters."""

import casadi as ca
import numpy as np
import pytest

from scripts.coupled_revision import influence, numeric, operators, system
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
        "erfinv(0.6*T)",
        "T**exp2(3)",
        "atan2(T,1+T**2)",
        "hypot(T,0.1)",
        "tan(T)",
        "sinc(T)",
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
        "tan(2*T)",
        "atan2(T,T)",
        "erfinv(T)",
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


def test_first_variation_obeys_transfer_and_interpolation():
    team = transport()
    team.law.schedules *= 2
    law = numeric.bundle(team, team.initial())
    curve = numeric.Engine(law, 5)()
    trace = influence.trace(law, 5, curve)
    # A constant amplitude of one is the fractional change in the transfer coefficient.
    direct = trace.propagate(0, np.ones((len(curve.y), 1)))
    _, jac = numeric.Engine(law, 5, [0], np.array([0.5]))()
    np.testing.assert_allclose(jac, direct, atol=1e-12)
    np.testing.assert_allclose(direct.sum(axis=1), 0.0, atol=1e-12)
    x, c, d = influence.centers(curve.levels, limit=3)
    assert d < 1e-12
    np.testing.assert_allclose(
        trace.binned(0, c, 3) @ x, trace.propagate(0, curve.levels), atol=1e-12
    )
    with pytest.raises(ValueError):
        trace.binned(0, c, 2)


def test_coupling_from_algebraic_to_differential_is_simulated():
    x, u, p, e = [ca.SX.sym(k, n) for k, n in zip("xupe", [1, 1, 1, 2], strict=True)]
    a = u + e[1]
    core = ca.Function(
        "q", [x, u, p, e], [a - p * x + e[0], ca.vertcat(x, a), ca.vertcat(x, a, u)]
    )
    law = flow.Law(
        core,
        ["x", "a", "u"],
        ["x", "a"],
        [
            flow.Port("x", ("a", "x"), ("x",), "rate"),
            flow.Port("a", ("u",), ("a",), "algebraic"),
        ],
        np.array([0.4]),
        [0],
        [flow.Schedule(np.zeros(1), np.ones((3, 1)), np.ones(2))],
    )
    team = system.System(law, np.zeros(1), np.ones(1))
    m = {"point": [0.4, 0.1], "terms": [{**term("T"), "axes": [[1, 0.0, 1.0]] * 2}]}
    f = numeric.replay(team, m, 4)
    trace = influence.trace(numeric.bundle(team, m), 4, f)
    response = trace.propagate(1, np.ones((3, 1)))
    np.testing.assert_allclose(response[:, 1, 0], 1.0)
    assert response[0, 0, 0] == 0.0
    assert response[2, 0, 0] > response[1, 0, 0] > 0.0
    second = {**term("T", 1), "axes": [[2, 0.0, 1.0]] * 2}
    m2 = {"point": [0.4, 0.1, 0.0], "terms": [*m["terms"], second]}
    assert team.preserves(m2)
    _, jac = numeric.Engine(numeric.bundle(team, m2), 4, [2], np.array([1.0]))()
    np.testing.assert_allclose(response * 1.5 * np.tanh(1.0), jac, atol=1e-12)


@pytest.mark.parametrize(
    "op,size",
    [(k, 8.0) for k in ("j0", "j1", "i0", "i1")]
    + [(k, 3.0) for k in ("dawsn", "erfcx", "erfi")],
)
def test_bounded_series_agree_at_edges_and_interior(op, size):
    t = {**term(op), "settings": [size]}
    x = ca.SX.sym("x")
    value = operators.symbolic(t, x, x)
    f = ca.Function("basis", [x], [value, ca.jacobian(value, x)])
    data = np.linspace(-1, 1, 201)
    y, j = f(data)
    np.testing.assert_allclose(
        y.full().ravel(), operators.numerical(t, data, data), atol=3e-12, rtol=2e-12
    )
    assert np.isfinite(j.full()).all()
    with pytest.raises(ValueError):
        operators.checked(op, "A*X+B*Y", (size, 0.1))


def test_shared_parameters_with_algebraic_inputs_respect_causality():
    x, u, p, e = [ca.SX.sym(k, n) for k, n in zip("xupe", [1, 1, 2, 2], strict=True)]

    def rate(reverse):
        i, j = (1, 0) if reverse else (0, 1)
        h = p[j] * (1.0 + e[j]) * u
        dx = p[i] * (1.0 + e[i]) * h
        core = ca.Function("joint", [x, u, p, e], [dx, x, ca.vertcat(x, h, u)])
        ports = [
            flow.Port("a", ("h",), ("x",), "coefficient"),
            flow.Port("b", ("u",), ("h",), "coefficient"),
        ]
        law = flow.Law(
            core,
            ["x", "h", "u"],
            ["x"],
            ports[::-1] if reverse else ports,
            np.ones(2),
            [0, 1],
            [flow.Schedule(np.zeros(1), np.ones((2, 1)), np.ones(1))],
        )
        terms = [
            {**term("T", k), "axes": [[a, 0.0, 1.0]] * 2} for k, a in [(i, 1), (j, 2)]
        ]
        return float(system.field(law, terms)(1, 1, [1, 1, 1, 1], [0, 0])[0])

    assert rate(True) == pytest.approx(rate(False))


def test_edit_precedes_use_of_rate_and_keeps_external_loss():
    from scripts.coupled_revision import inherited

    x, u, p, e = [ca.SX.sym(k, n) for k, n in zip("xupe", [3, 2, 1, 2], strict=True)]
    dx = -x[0] - u[1] - x[2]
    core = ca.Function(
        "paired",
        [x, u, p, e],
        [ca.vertcat(dx + e[0], dx - x[1] + e[1], -x[2]), x[:2], ca.vertcat(x, u)],
    )
    law = flow.Law(
        core,
        ["x", "y", "z", "w", "loss"],
        ["x", "y"],
        [
            flow.Port("x", ("x", "z", "loss"), ("x",), "rate"),
            flow.Port("y", ("loss", "x", "y"), ("y",), "rate"),
        ],
        np.ones(1),
        [0],
        [flow.Schedule(np.zeros(3), np.ones((2, 2)), np.ones(1))],
    )
    amended = inherited._coupled(law)
    assert amended.ports[0].sources == ("x",)
    d, _, levels = amended.core([0.0, 1.0, 0.0], [0.0, 2.0], [1.0], [1.0, 0.0])
    np.testing.assert_array_equal(d.full().ravel(), [-1.0, -2.0, 0.0])
    assert float(levels[-1]) == 2.0
    contract = inherited.Contract(neutral=True)
    core = system.field(amended, [term("T")])
    assert inherited.verify(contract, core, [1.0, 0.1])["eligible"]
    assert not inherited.verify(contract, core, [1.0, 8.0])["eligible"]


def test_independent_solver_unequal_lengths_and_algebraic_readout():
    from scripts.coupled_revision import replay

    x, u, p, e = [ca.SX.sym(k, n) for k, n in zip("xupe", [1, 1, 1, 1], strict=True)]
    h = u + e
    body = ca.Function("derive", [x, u, p, e], [p * h - x, h, ca.vertcat(x, h, u)])
    times = [
        flow.Schedule(
            np.array([0.0]), np.linspace(0.1, 1.0, n)[:, None], np.full(n - 1, 0.5)
        )
        for n in (2, 7, 2)
    ]
    law = flow.Law(
        body,
        ["x", "h", "u"],
        ["h"],
        [flow.Port("h", ("u",), ("h",), "algebraic")],
        np.ones(1),
        [0],
        times,
    )
    team = system.System(law, np.zeros(1), np.ones(1))
    model = {
        "point": [1.0, 0.25],
        "terms": [{**term("erfi"), "axes": [[2, 0.0, 1.0]] * 2}],
    }
    expected = numeric.replay(team, model, 2).y
    y = replay.alternative(law, model, 2)
    np.testing.assert_allclose(np.vstack(y), expected, atol=1e-12)
    item = replay.export({}, model, 2)
    with pytest.raises(ValueError, match="Different portable revision"):
        replay.predict(item | {"parts": 1}, [])
