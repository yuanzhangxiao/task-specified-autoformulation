"""Small synthetic equations only. Protect against overinterpreting a readout."""

from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest

from scripts.paper_evidence import state_audit as audit


def model():
    x = ca.SX.sym("x", 3)
    u = ca.SX.sym("u")
    h, w, z = ca.vertsplit(x)
    rates = ca.vertcat(u - h, h - w, 2 - 0.4 * z - 3 * ca.tanh(1.5 - 5 * h + w))
    y = 11 + 2 * z
    return x, u, rates, y


def test_physical_source_extraction():
    x, _, rates, y = model()
    r = audit.extract(x, rates, y, 0.5)
    assert r.decay == pytest.approx(0.2)
    assert r.center == pytest.approx(4.2)
    assert r.intercept == pytest.approx(1.5)
    assert r.slopes == (-5, 1)
    assert r.gain == pytest.approx(-3)


def test_hidden_replay_and_period_summary():
    x, u, f, y = model()
    p = ca.SX.sym("a", 1)
    e = ca.SX.sym("q", 1)
    t = np.linspace(0, 4, 41)
    core = ca.Function("rhs", [x, u, p, e], [f, y, x])
    law = SimpleNamespace(core=core, point=[0.0], ports=["port"])
    obs, stepper = audit.integrator(law, 0.05, 0.5)
    sch = SimpleNamespace(signals=np.zeros((len(t), 1)), start=np.zeros(3))
    target = obs.drive(np.zeros(2)) / 0.2
    pred = target + (11 - target) * np.exp(-0.2 * t)
    trace = audit.trace(stepper, obs, sch, t, pred, 2)
    assert trace.maximum_gap < 1e-8
    assert trace.stages.shape == (80, 4, 2)
    r = audit.compare(obs, trace, pred, 10, 0.1, 2)
    assert r["max_state_distance"] == 0
    assert r["minimum_max_error_bound"] == 0
    with pytest.raises(ValueError, match="reconstruction"):
        audit.trace(stepper, obs, sch, t, pred + 1, 2)
    with pytest.raises(ValueError, match="regular"):
        audit.trace(stepper, obs, sch, t * t, pred, 2)
    with pytest.raises(ValueError, match="two complete"):
        audit.compare(obs, trace, pred, 21, 0.1, 2)


def test_failure_outside_supported_class():
    x, u, f, y = model()
    for change in (
        [x[2], 0, 0],
        [0, 0, x[0]],
        [0, 0, ca.tanh(x[1])],
        [0, 0, x[2] * x[0]],
        [0, 0, u],
    ):
        with pytest.raises(ValueError):
            audit.extract(x, f + ca.vertcat(*change), y, 0.5)
    for other in (x[0], y + x[0], y * x[2], y * u):
        with pytest.raises(ValueError):
            audit.extract(x, f, other, 0.5)
