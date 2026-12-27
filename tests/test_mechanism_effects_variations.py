"""Sensitivity meaning, hidden path intervention, readouts and coordinate mixing."""

import casadi as ca
import numpy as np
import pytest
from scipy.linalg import expm

from scripts.feedback_paths import integrate
from scripts.mechanism_effects import system, variations
from scripts.process_evidence.coordinates import Link, Solver
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_mechanism_effects_system import record
from tests.test_process_evidence_coordinates import varying


def linear(a, b, c, d, held=1.0):
    # y' = -2y + a z + u, z' = D z + b y + c u.
    t = np.linspace(0, 1, 21)
    steps = np.diff(t)
    x = ca.SX.sym("x", 1 + len(d))
    u = ca.SX.sym("u")
    rhs = ca.vertcat(
        -2 * x[0] + ca.dot(ca.DM(a), x[1:]) + u,
        ca.DM(d) @ x[1:] + ca.DM(b) * x[0] + ca.DM(c) * u,
    )
    values = np.full((1, len(steps)), held)
    return system.System(
        ("a",),
        ("v",),
        x,
        u,
        rhs,
        None,
        np.zeros((1 + len(d), 1)),
        values,
        values,
        np.array([len(steps)]),
        steps,
        8,
    )


def test_compare_matrix_exponential_delayed_drive_and_self_weakening():
    d = [[-1, 0], [1, -1]]
    s = linear([0, 1], [0, -1], [1, 0], d)
    out = variations.integrate(s, s.fine)
    t = np.r_[s.delta.cumsum(), 0]
    np.testing.assert_allclose(out.local[0, 1], 0)
    np.testing.assert_allclose(out.local[0, 0], -1)
    np.testing.assert_allclose(out.via[0, 1], 1 - (t + 1) * np.exp(-t), atol=2e-10)
    np.testing.assert_allclose(out.via[0, 0], np.exp(-t) - 1, atol=2e-10)
    np.testing.assert_allclose(out.frozen[0, 0], (1 - np.exp(-2 * t)) / 2, atol=2e-10)
    aug = np.array([[-2, 0, 1, 1], [0, -1, 0, 1], [-1, 1, -1, 0], [0, 0, 0, 0]])
    truth = np.array([(expm(dt * aug))[0, -1] for dt in t])
    np.testing.assert_allclose(out.free[0, 0], truth, atol=2e-10)
    np.testing.assert_allclose(out.predictions[0], truth[:-1], atol=2e-10)


def test_linear_hidden_reparameterization():
    a, b, c, d = map(np.array, ([0.0, 1], [0.0, -1], [1.0, 0], [[-1.0, 0], [1, -1]]))
    h = np.array([[1.0, 3], [1.0, 1.0]])
    orig = variations.integrate(linear(a, b, c, d), 8)
    moved = variations.integrate(
        linear(a @ np.linalg.inv(h), h @ b, h @ c, h @ d @ np.linalg.inv(h)), 8
    )
    for attr in (
        "predictions",
        "direct",
        "free",
        "via",
        "local",
        "clamped",
        "contrast",
    ):
        np.testing.assert_allclose(
            getattr(orig, attr), getattr(moved, attr), atol=1e-11
        )


def test_training_predictions_agree_with_original_kernel():
    rows, m = oscillator()
    b = brief()
    data = integrate.Data.prepare(b, rows)
    field = integrate.Field.build(b, m)
    p = np.full(field.count, 0.3)
    s = system.fitted(b, data.mesh, record(m, p))
    trace = variations.integrate(s, s.fine)
    orig, _ = integrate.Integrator(field, data.mesh, s.fine).run(p)
    np.testing.assert_allclose(trace.predictions, orig[:1], atol=1e-12)
    np.testing.assert_allclose(trace.free[:, :, -len(rows) :], 0.0)
    with pytest.raises(ValueError):
        variations.integrate(s, 0)


@pytest.mark.parametrize("link", ["linear", "log", "odds"])
def test_input_moves_readout_and_hidden_feedback_with_separate_event_reset(link):
    b, rows, data = varying()
    law = Link(link, "ratio", "linear", 2.0, "u1", "y1")
    p = np.array([0.1, 0.2, -0.4, 0.5, 0.2] + ([0.1] if link == "odds" else []))
    s = system.fitted(b, data.mesh, record(law, p))
    trace = variations.integrate(s, s.fine)
    y, _ = Solver(b, law, data.mesh, s.fine).run(p)
    np.testing.assert_allclose(trace.predictions, y, atol=1e-12)
    np.testing.assert_allclose(trace.frozen, trace.direct)
    np.testing.assert_allclose(trace.contrast, trace.via, atol=1e-14)
    assert np.max(trace.direct) < 0 and np.min(trace.via[:, :, : -len(rows)]) > 0
    assert trace.free.shape == (1, 1, len(s.delta) + len(rows))
    assert np.all(trace.via[:, :, -len(rows) :] == 0)
