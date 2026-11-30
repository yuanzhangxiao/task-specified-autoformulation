"""Evidence, causality, and abstention checks for reusable drive revisions."""

from dataclasses import asdict

import numpy as np
import pytest

from autoformalism.research.equilibrium_revision import (
    Calibration,
    Revision,
    calibrate,
    enumerate_revisions,
    ordered_excursion,
    pulse_drive,
    resting_drive,
)


def test_calibration_uses_explicit_rest_and_supports_ragged_grids():
    t = [np.array([2, 4, 8, 12]), np.array([1, 2, 3])]
    targets = [[4, 3, 2, 2], [2, 8, 1]]
    sources = {
        "x": [[-2, 2, 2, 2], [3, 6, 7]],
        "offset": [[1] * 4, [3] * 3],
        "constant": [[1] * 4, [1] * 3],
        "drifting": [[1, 1.1, 2, 3], [3, 2, 1]],
    }
    cal = calibrate(t, targets, sources, [True, False], stability_fraction=0)
    assert cal.level == 2
    assert cal.references == {"x": 2, "offset": 1}
    assert cal.source_scales["offset"] == pytest.approx(np.std([1] * 4 + [3] * 3))
    assert cal.target_scale == pytest.approx(np.std([*targets[0], *targets[1]]))
    assert Calibration(**asdict(cal)) == cal


def test_trapezoid_reference_and_rest_compatibility():
    # On the irregular grid the last 50% spans t=4..6. Its average is 4.
    t = [[2, 3, 6], [2, 3, 6]]
    y = [[1, 2, 5], [0, 80, 120]]
    cal = calibrate(t, y, {}, [True, False], tail_fraction=0.5)
    assert cal.level == pytest.approx(4)
    assert cal.references == {}
    assert calibrate(t, y, {}, [False, False]) is None
    assert calibrate(t, y, {}, [True, True]) is None
    assert calibrate(t, [[1, 1, 1], [3, 3, 3]], {}, [True, True]) is None
    assert calibrate(t, [[-1, 1, 1], [3, 3, 3]], {}, [True, False]) is None


def test_enumeration_is_bounded_by_roles_and_declared_sources():
    flags = {"needs_rest": True, "needs_dip": True, "needs_rise": True}
    assert enumerate_revisions(["a"], nonnegative=False, relaxation=True, **flags) == ()
    assert enumerate_revisions(["a"], nonnegative=True, relaxation=False, **flags) == ()
    assert enumerate_revisions(["a"], nonnegative=True, relaxation=True) == ()
    candidates = enumerate_revisions(
        ["b", "a", "a"], nonnegative=True, relaxation=True, **flags
    )
    assert candidates[0] == Revision("fixed")
    assert candidates[1:] == tuple(
        Revision(op, s, d)
        for op in ("modulated", "pulse")
        for s in ("a", "b")
        for d in (-1, 1)
    )
    assert len(set(candidates)) == 9
    with pytest.raises(ValueError, match="revision"):
        Revision("pulse", "a", 0)


def test_source_drives_nest_and_preserve_neutral_level_and_sign():
    cal = Calibration(3.5, 2, {"x": 4}, {"x": 2})
    x = [2, 4, 6]
    fixed = resting_drive(Revision("fixed"), x, cal, 4)
    for direction in (-1, 1):
        proposal = Revision("modulated", "x", direction)
        np.testing.assert_array_equal(resting_drive(proposal, x, cal, 0), fixed)
        values = resting_drive(proposal, x, cal, 3)
        assert 0 < values.min() < values.max() == 3.5
        assert values[1] == 3.5
        assert values[1 + direction] == pytest.approx(3.5 * np.exp(-3))
    with pytest.raises(ValueError, match="calibration"):
        resting_drive(Revision("modulated", "unknown", 1), x, cal, 1)


def test_pulse_is_causal_initial_displacement_and_decays_homogeneously():
    cal = Calibration(0, 4, {"x": -3}, {"x": 2})
    op = Revision("pulse", "x", -1)
    t = [100, 101, 105]
    # Three events with independent initial conditions; no future source samples.
    q = pulse_drive(op, t, [-1, -3, -5], cal, 2, 5)
    assert q.shape == (3, 3)
    np.testing.assert_array_equal(q[:2], 0)
    np.testing.assert_allclose(q[2], 8 * np.exp(-np.array([0, 1, 5]) / 5))
    np.testing.assert_allclose(pulse_drive(op, [0, 1, 5], -5, cal, 2, 5), q[2])
    np.testing.assert_array_equal(pulse_drive(op, t, -5, cal, 0, 5), 0)
    with pytest.raises(ValueError, match="positive decay"):
        pulse_drive(op, t, -5, cal, 2, 0)


def test_ordered_evidence_uses_realizable_peak_before_dip():
    t = [0, 1, 6, 7, 10, 14]
    y = [3, 0, 5, 1, 2, 4]
    p = [3, 3, 3.1, 2, 6, 0]
    result = ordered_excursion(t, y, p, 2, 0.5)
    assert result["observed_sequence"] and result["predicted_sequence"]
    assert result["observed_peak_index"] == 2
    assert result["observed_dip_index"] == 3
    assert result["predicted_peak_index"] == 4
    assert result["predicted_dip_index"] == 5
    assert result["missing_rise"] and result["missing_sequence"]
    assert result["floor_gap"] == 2
    assert result["peak_error"] == pytest.approx(-1.9)
    assert result["dip_error"] == 1
    unobserved = ordered_excursion([1, 2, 3], [7, 3, 8], [7, 10, 4], 6, 0.5)
    assert not unobserved["observed_sequence"]
    assert unobserved["observed_peak_index"] is None
    assert not unobserved["missing_rise"] and not unobserved["missing_sequence"]


@pytest.mark.parametrize(
    ("times", "y", "controls"),
    [
        ([[0, 0]], [[1, 1]], [True]),
        ([[0, 1]], [[np.nan, 1]], [True]),
        ([[0, 1]], [[1, 2, 3]], [True]),
        ([[0, 1]], [[1, 2]], []),
        ([[0, 1]], [[1, 2]], ["train"]),
    ],
)
def test_malformed_evidence_is_identified(times, y, controls):
    with pytest.raises(ValueError):
        calibrate(times, y, {}, controls)
