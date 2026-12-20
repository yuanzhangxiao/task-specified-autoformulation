"""The ambiguity calculation only needs supplied forcing and time."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.graph_diagnosis import radius
from scripts.orion_feedback.data import Event


def sample(value):
    time = np.linspace(0, 3, 18)
    return Event(time, np.full_like(time, value), np.array([np.nan]))


def test_linear_ramp_is_inside_every_cell():
    t = np.array([0.0, 1.0])
    mesh = radius.net(t, t, 0.015)
    mid = (np.arange(len(mesh.dt)) + 0.5) * mesh.dt
    assert max(mesh.radii) <= 0.015 + 1e-12
    for j, k in enumerate(radius.support.RATES):

        def at(tau, rate=k):
            return tau + np.expm1(-tau * rate) / rate

        np.testing.assert_allclose(mesh.points[:, j + 1], at(mid), atol=5e-15)
        for endpoint in [mid - mesh.dt / 2, mid + mesh.dt / 2]:
            assert np.all(
                abs(mesh.points[:, j + 1] - at(endpoint)) <= mesh.radii + 1e-14
            )
    rate = 4.0
    y = radius.filtered(mesh, np.ones((len(mesh.dt), 1)), rate)
    assert y[0, 0] == pytest.approx(1 - np.exp(-rate))


def test_tight_guarantee_for_separated_constant_commands():
    data = [sample(-1), sample(1)]
    bank = radius.Coverage(data, 0.005)
    ref = sample(0.0)
    exact = float(np.mean((1 - np.exp(-16 * ref.t[1:] / 3)) ** 2))
    bounds = bank.evaluate(ref)
    for label, rows in bounds.items():
        assert rows["low"] <= exact + 1e-14 and rows["high"] >= exact - 1e-14
        assert rows["high"] - rows["low"] <= 6 * bank.delta * float(label) + 1e-8
    assert bank.evaluate(data[1])["8.0"] == {"low": 0.0, "high": 0.0}


def test_geometry_does_not_see_observations_and_uses_joint_history():
    zero = sample(0.0)
    up = sample(1.0)
    p = Event(zero.t, np.r_[np.ones(8), np.zeros(10)], np.full(18, 1e9))
    bank = radius.Coverage([zero, up], 0.002)
    v = bank.evaluate(p)
    assert v["4.0"]["low"] > 0.01
    assert v == bank.evaluate(Event(p.t, p.u, np.array([])))

    def convert(e):
        return Event(3 * e.t + 4, 10 - 9 * e.u, e.y)

    scale = radius.Coverage([convert(zero), convert(up)], 0.002)
    assert abs(scale.evaluate(convert(p))["4.0"]["low"] - v["4.0"]["low"]) < 0.01
    with pytest.raises(ValueError):
        radius.Coverage([zero], 0.1)
    with pytest.raises(ValueError):
        radius.net(p.t, p.u, 0)
    with pytest.raises(ValueError):
        radius.net(p.t, p.u, 1e-12)
