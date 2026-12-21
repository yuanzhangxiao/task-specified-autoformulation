"""One-gain controls and strict formula binding in coupled systems."""

import numpy as np
import pytest

from scripts.shape_screen import bindings, controls, diagnose, locations

pytest.importorskip("casadi")


def test_rank_excludes_a_direction_that_only_one_event_can_estimate():
    # A large response restricted to event 1 receives no transfer credit.
    r = np.array([100.0, 1.0, 1.0, 1.0])
    paired = np.column_stack(([1, 0, 0, 0], [0, 1, 1, 1]))
    options = [{"name": "rare"}, {"name": "common"}]
    out = bindings.nomination(r, paired, (1, 1, 1, 1), options)
    assert out["binding"] == options[1] and out["gain"] == 1
    assert out["residual_score"] == 2500
    assert bindings.nomination(r, 0 * paired, (1, 1, 1, 1), options) is None
    with pytest.raises(ValueError):
        bindings.nomination(r, paired, (2, 1, 1), options[:1])


def test_centered_readout_and_rejected_shape():
    law = controls.model(controls.schedules(2))
    point = [0.0, 0.0, 0.0]
    bounds = {"b": (0.0, 2.0)}
    bound, info = bindings.bind(law, 3, bounds, ("exp(-X**2)",))
    assert [v["scale"] for v in info] == [1, 3]
    for v in (0, 2):
        u = np.array([0, 0, 0, v])
        _, z, _ = bound.core(point, u, [2.0, 0.0], [])
        assert float(z[1]) == pytest.approx(
            0.2 * v + 2 * (np.exp(-(np.tanh(v / 2) ** 2)) - 1)
        )
    with pytest.raises(ValueError):
        bindings.bind(law, 3, bounds, ("X/(Y-1)",))
    with pytest.raises(ValueError):
        bindings.bind(law, 3, {"u": (1, 1)}, ("X",))
    with pytest.raises(ValueError):
        bindings.bind(law, 3, bounds, ("open(X)",))


def test_multiequation_replay_retains_control_and_can_resume(tmp_path):
    design = controls.schedules(5)
    law = controls.model(design)
    reference = controls.simulate(design, "none")
    rows = [{"targets": v} for v in controls.simulate(design, "@z")]
    report = diagnose.assessment(law, rows, reference)
    before = law.point.copy()
    out = locations.trial(law, 0, report, rows, tmp_path, "key")
    assert out["extra"]["binding"]["arguments"] == ["u"]
    assert out["extra"]["best"]["loss"] < out["simple"]["best"]["loss"] < out["parent"]
    assert out == locations.trial(law, 0, report, rows, tmp_path, "key")
    np.testing.assert_array_equal(before, law.point)
    with pytest.raises(ValueError, match="Checkpoint plan"):
        locations.trial(law, 0, report, rows, tmp_path, "another key")


def test_linked_coefficient_changes_cannot_flip_sign():
    from tests.test_shape_screen_typed import build

    law = build(True)
    i = [q.name for q in law.ports].index("couple")
    amended, _ = bindings.bind(law, i, {"@z": (0.0, 1.0)}, ("X",))
    for a in [-100.0, -0.8, 0.0, 0.8, 100.0]:
        rates, values, _ = amended.core([1.0, 1.0], [0.0, 0.0], [a], [])
        assert float(values[1]) >= 0
        assert float(values[1] + rates[1]) == pytest.approx(0.0)
