"""Feedback and directly driven latent contributions are different interventions."""

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from scripts.mechanism_effects import routes, system, variations
from scripts.mechanism_effects.directions import Bounds
from scripts.mechanism_effects.walks import NEG, POS
from scripts.process_evidence.coordinates import Link
from tests.test_mechanism_effects_system import record
from tests.test_mechanism_effects_variations import linear
from tests.test_process_evidence_coordinates import varying


def test_single_loop_opposes_without_input_to_latent():
    # y'' + 2 y' + y = 0 after a unit step, y(0) = 0, y'(0) = 1.
    s = linear([1], [-1], [0], [[0]])
    b = Bounds({("a", "v"): POS, ("z", "a"): NEG, ("a", "z"): POS}, ("z",), {})
    d = routes.split(s, b, 8, keep=True)
    row = d["rows"][0]
    parts = row["series"]
    t = np.cumsum(s.delta)
    fixed = (1 - np.exp(-2 * t)) / 2
    np.testing.assert_allclose(parts["bypass"], fixed, atol=2e-9)
    np.testing.assert_allclose(parts["relay"], 0)
    np.testing.assert_allclose(parts["return"], t * np.exp(-t) - fixed, atol=2e-9)
    assert row["certificates"]["relay"]["bound"] == "zero"
    assert row["certificates"]["return"]["kernel"]["initial"] == "negative"
    # The impulse (1-t) exp(-t) changes sign even though its integral never does.
    assert row["certificates"]["full"]["kernel"]["global"] == "changes"
    assert row["certificates"]["full"]["step"]["global"] == "nonnegative"
    assert row["stats"]["return"]["direction"] == "negative"


def test_feedforward_without_feedback():
    s = linear([2], [0], [1], [[-1]])
    b = Bounds({("a", "v"): POS, ("z", "v"): POS, ("a", "z"): POS}, ("z",), {})
    d = routes.split(s, b, 8, keep=True)
    r = d["rows"][0]
    t = np.cumsum(s.delta)
    np.testing.assert_allclose(r["series"]["relay"], (1 - np.exp(-t)) ** 2, atol=1e-8)
    assert r["certificates"]["relay"]["bound"] == "positive"
    assert r["certificates"]["return"]["kernel"]["global"] == "zero"
    np.testing.assert_allclose(r["series"]["return"], 0)


def test_algebraic_observation_is_not_a_separate_dynamic_state():
    b, _, data = varying()
    law = Link("odds", "log", "linear", 2.0, "u1", "y1")
    s = system.fitted(b, data.mesh, record(law, [0.1, 0.2, -0.6, 0.25, 0.2]))
    with pytest.raises(ValueError, match="algebraic"):
        routes.lift(s)
    assert routes.split(s, None, 8)["status"] == "algebraic"


def test_multiple_measured_variables_feedback_and_a_nonlinear_change_of_coordinates():
    # Substitution requires the inverse coordinate map.
    x = ca.SX.sym("x", 3)
    u = ca.SX.sym("u", 2)
    t = np.linspace(0, 1, 21)

    def transformed(move):
        # q=sinh(z), q'=cosh(z) z'
        z = ca.asinh(x[2]) if move else x[2]
        dz = (x[1] + u[1] - z) * (ca.cosh(z) if move else 1)
        dx = ca.vertcat(-2 * x[0] + u[0] + z, x[0] - x[1], dz)
        inputs = np.ones((2, len(t) - 1))
        return system.System(
            ("a", "b"),
            ("u", "v"),
            x,
            u,
            dx,
            None,
            np.zeros((3, 1)),
            inputs,
            inputs,
            np.array([len(t) - 1]),
            np.diff(t),
            8,
        )

    s, other = transformed(False), transformed(True)
    a = routes.integrate(s, routes.lift(s), 8)
    b = routes.integrate(other, routes.lift(other), 8)
    for k in routes.PICKS:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-8, atol=1e-10)
    assert a["return"][0, 0, -2] > 0 and a["relay"][0, 0, -2] == 0
    assert a["relay"][0, 1, -2] > 0 and a["bypass"][1, 1, -2] == 0
    np.testing.assert_allclose(a["full"], variations.integrate(s, 8).free, atol=1e-10)
    assert len(routes.split(other, None, 8)["rows"]) == 4


def test_sum_is_required(monkeypatch):
    s = linear([1], [1], [1], [[-1]])
    fn = variations.integrate

    def inconsistent(*args):
        initial = fn(*args)
        return replace(initial, free=initial.free + 1)

    monkeypatch.setattr(variations, "integrate", inconsistent)
    assert routes.split(s, None, 8)["status"] == "unresolved"


def test_measured_intermediate_does_not_imply_a_cycle():
    y = ca.SX.sym("state", 3)
    u = ca.SX.sym("driver")
    delta = np.full(20, 0.05)
    signals = np.zeros((1, 20))
    law = ca.vertcat(-y[0] + u, -y[1] - y[2], -y[2] + y[0])
    s = system.System(
        ("a", "b"),
        ("u",),
        y,
        u,
        law,
        None,
        np.zeros((3, 1)),
        signals,
        signals,
        np.array([20]),
        delta,
        8,
    )
    x = routes.integrate(s, routes.lift(s), 8)
    np.testing.assert_allclose(x["full"][1], x["return"][1], atol=1e-13)
    assert x["return"][1, 0, -2] < 0
    np.testing.assert_allclose(x["relay"], 0)
    np.testing.assert_allclose(variations.integrate(s, 8).via[1, 2], 0)


def test_late_nan_cannot_be_masked_by_a_good_first_component():
    clean = {"full": np.ones((1, 2)), "internal": np.ones((1, 2))}
    dirty = clean | {"internal": np.array([[1.0, np.nan]])}
    with pytest.raises(ArithmeticError):
        routes.discrepancies(dirty, clean)
    with pytest.raises(ArithmeticError):
        routes.discrepancies(clean, dirty)
