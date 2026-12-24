"""Independent transfer checks on a unit-scaled sensor with two restarts."""

import math
from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from scripts.coupled_revision.numeric import Engine
from scripts.latent_hybrid import explain
from scripts.latent_predictions import dynamics as dyn
from scripts.shape_screen.flow import Law, Schedule


def sensor(gain=-2, feedback=0, second=1.0):
    # d = 5 + 4u, z = 5 - 2m and y = 9 + gain*z.
    # One solver unit is three public units. tau is 1 in public units.
    x = ca.SX.sym("x", 2)
    a = ca.SX.sym("a", 0)
    q = ca.SX.sym("q", 0)
    e = ca.SX.sym("e", 0)
    d = 5 + 4 * x[0]
    z = 5 - 2 * x[1]
    y = 9 + gain * z
    core = ca.Function(
        "sensor",
        [x, a, q, e],
        [
            ca.vertcat(feedback * x[1], 3 * (d - z) / (-2)),
            ca.vertcat(d, y),
            ca.vertcat(x, y),
        ],
    )
    t = np.linspace(0, 6, 121)
    rows = [
        Schedule(np.array([v, 0.0]), np.zeros((len(t), 0)), np.diff(t) / 3)
        for v in (1.0, second)
    ]
    law = Law(
        core,
        ["light", "latent", "sensor"],
        ["light", "sensor"],
        [],
        np.array([]),
        [],
        rows,
    )
    events = [{"time": t, "initial": {"light": 5 + 4 * x.start[0]}} for x in rows]
    return law, explain.transfer(law, events, "light", "latent", "sensor"), events


@pytest.mark.parametrize("kind", dyn.FAMILIES)
def test_sign_clock_coordinate_and_serial_reset(kind):
    law, item, events = sensor()
    assert item["scale"] == pytest.approx(-2.0)
    assert item["time_constant"] == pytest.approx(1.0)
    new = dyn.compile_law(law, item, events, dyn.Scale(5.0, 4.0), kind)
    y = Engine(new, 8)().y[:, 1].reshape(2, -1)
    expected = [
        -1 + 8 * dyn.isolated(kind, "step", 1, t, -1) for t in events[0]["time"]
    ]
    for v in y:
        np.testing.assert_allclose(v, expected, atol=5e-9, rtol=1e-9)
    np.testing.assert_array_equal(y[0], y[1])
    assert len(law.levels) == 3 and law.schedules[0].start.shape == (2,)


@pytest.mark.parametrize("kind", dyn.FAMILIES)
def test_analytic_sensitivities_and_closed_loop(kind):
    law, item, events = sensor(gain=1, feedback=0.2)
    cal = dyn.Scale(4, 3)
    new = dyn.compile_law(law, item, events, cal, kind)
    engine = Engine(new, 4, new.free, np.full(2, dyn.LIMIT))
    z = np.array([0.3, -0.1])
    y, j = engine(z)
    for i, b in enumerate(np.eye(2) * 1e-5):
        diff = (engine(z + b)[0] - engine(z - b)[0]) / 2e-5
        np.testing.assert_allclose(j[:, :, i], diff, atol=1e-7, rtol=1e-6)
    if kind in ("rescaled", "single"):
        np.testing.assert_allclose(engine()[0], Engine(law, 4)().y, rtol=1e-11)
        other = dyn.compile_law(law, item, events, cal, "single")
        np.testing.assert_allclose(
            y, Engine(dyn.point(other, z * dyn.LIMIT), 4)().y, atol=1e-10
        )


def test_registered_control_pulses_are_signed_and_can_cross():
    serial = dyn.isolated("serial", "pulse", 1, 2, 1)
    assert serial == pytest.approx(3 * math.exp(-2) - 5 * math.exp(-4))
    assert serial > dyn.isolated("single", "pulse", 1, 2, 1)
    assert dyn.isolated("serial", "pulse", 1, 0.5, 1) < dyn.isolated(
        "single", "pulse", 1, 0.5, 1
    )
    with pytest.raises(ValueError):
        dyn.isolated("unrequested", "step", 1, 2, 1)


def test_wrong_sign_change_and_target_leak_blocked():
    law, item, events = sensor()
    for bad in (
        item | {"direct_slope": 2},
        item | {"scale": 1},
        item | {"receiver": "rate"},
    ):
        with pytest.raises(ValueError):
            dyn.compile_law(law, bad, events, dyn.Scale(5.0, 4.0), "serial")
    obs = [
        row | {"trajectory_id": str(i), "targets": {"light": [5] * 120 + [6]}}
        for i, row in enumerate(events)
    ]
    assert dyn.scale(law, item, obs) == dyn.Scale(5, 1)
    with pytest.raises(ValueError):
        dyn.compile_law(law, item, obs, dyn.Scale(5, 1), "single")
    with pytest.raises(ValueError):
        dyn.scale(law, item, [r | {"split": "val"} for r in obs])
    with pytest.raises(ValueError):
        dyn.scale(law, item, [r | {"targets": {"light": [5] * 121}} for r in obs])
    with pytest.raises(ValueError):
        dyn.point(law, [2.0, 0.0])
    with pytest.raises(ValueError):
        replace(dyn.Scale(1, 1), amplitude=float("inf"))


def test_local_fit_recovers_unknown_delay_and_rejects_evaluation_targets():
    from scripts.latent_predictions import fit

    law, item, events = sensor(gain=1, feedback=0.18, second=0.23)
    cal = dyn.Scale(5, 4)
    test = dyn.compile_law(law, item, events, cal, "serial")
    wanted = np.log([1.3, 0.58])
    y = Engine(dyn.point(test, wanted), 4)().y
    rows = []
    for i, (ev, a) in enumerate(zip(events, np.split(y, 2), strict=True)):
        rows.append(
            ev
            | {
                "trajectory_id": "item" + str(i),
                "targets": {"light": a[:, 0], "sensor": a[:, 1]},
            }
        )
    fitted = fit.optimize(test, 4, rows, {"light": 4, "sensor": 3})
    assert 1 < fitted["calls"] <= 36 and fitted["fit_nmse"] < 1e-13
    np.testing.assert_allclose(fitted["params"], wanted, atol=2e-7)
    with pytest.raises(ValueError, match="training"):
        fit.optimize(
            test, 4, [r | {"split": "val"} for r in rows], {"light": 4, "sensor": 3}
        )


@pytest.mark.parametrize("strength", [0.0, 1 / 16, 1.0, 2.0])
def test_unknown_strength_reuses_public_coordinate_change(strength):
    from scripts.latent_predictions.strength import candidate

    law, item, events = sensor(gain=1)
    kind, cal = candidate(dyn.Scale(5, 4), strength)
    new = dyn.compile_law(law, item, events, cal, kind)
    y = Engine(new, 8)().y[:121, 1]
    np.testing.assert_allclose(
        y, 14 + 4 * (-np.expm1(-events[0]["time"])) / (1 + strength), rtol=1e-8
    )
    with pytest.raises(ValueError):
        candidate(cal, -1)


def test_strength_score_preserves_domain_warning_and_excludes_initial_sample():
    from scripts.latent_predictions.strength import check

    result = check(
        {},
        {"warnings": ["sign"], "gap": 0.0, "curves": [{"k": [-5.0, 2.0, 4.0]}]},
        [{"targets": {"k": [13.0, 2.0, 3.0]}}],
        {"k": 2.0},
    )
    assert result["warnings"] == ["sign"]
    assert result["nmse"] == pytest.approx(0.125)


@pytest.mark.parametrize(
    "gain,ratio,sign", [(1.0, 1.0, -2.0), (0.6, 3.0, 1.0), (2.1, 0.47, -1.6)]
)
def test_combined_operator_has_the_declared_scaling_signature(gain, ratio, sign):
    from scripts.latent_predictions import composition

    law, item, events = sensor(gain=sign, second=2.0)
    new = composition.compose(law, item, events, dyn.Scale(5.0, 4.0))
    point = dyn.point(new, np.log([gain, ratio]))
    y = Engine(point, 8)().y[:, 1].reshape(2, -1)
    changes = []
    for i, (row, values) in enumerate(zip(events, y, strict=True)):
        x = 1 + i
        t = row["time"] / ratio
        z = 5 + 4 * gain * x / (1 + x) * (1 - (1 + 2 * t) * np.exp(-2 * t))
        np.testing.assert_allclose(values, 9 + sign * z, atol=3e-8)
        changes.append(abs(values[-1] - values[0]))
    assert 1 < changes[1] / changes[0] < 2
    assert changes[1] / changes[0] == pytest.approx(4 / 3, abs=3e-8)


def test_combined_operator_closed_loop_integrator_gradient():
    from scripts.latent_predictions import composition

    law, item, events = sensor(gain=1, feedback=0.2, second=-1.0)
    new = composition.compose(law, item, events, dyn.Scale(5.0, 4.0))
    engine = Engine(new, 6, new.free, np.full(2, dyn.LIMIT))
    z = np.array([0.18, -0.17])
    _, sens = engine(z)
    for i, b in enumerate(np.eye(2) * 1e-5):
        numerical = (engine(z + b)[0] - engine(z - b)[0]) / 2e-5
        np.testing.assert_allclose(sens[:, :, i], numerical, atol=1e-7, rtol=1e-6)
