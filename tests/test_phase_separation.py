"""Controls for nearby-state comparisons on the training clock."""

import numpy as np
import pytest

from autoformalism.research import phase_separation as phase


def test_reconstructed_memory_for_interpolated_unit_ramp():
    pytest.importorskip("casadi")
    t = np.arange(11.0)
    law = "exp(logk)*(I-autoM0)"
    x = phase.reconstruct(law, {"logk": 0.0}, t, 0)
    np.testing.assert_allclose(x, t - 1 + np.exp(-t), atol=1e-12)
    with pytest.raises(ValueError, match="affine"):
        phase.reconstruct("I**2-autoM0", {}, t, 0)
    with pytest.raises(ValueError, match="stable"):
        phase.reconstruct("I+autoM0", {}, t, 0)
    with pytest.raises(ValueError, match="drivers"):
        phase.reconstruct("Gp-autoM0", {}, t, 0)


def panel():
    t = np.arange(61)
    y = np.interp(t, [0, 12, 24, 42, 60], [0, 12, 0, 18, 0])
    return np.column_stack((y, y, y, t, y, y, t))[None, :, :]


def test_memory_can_distinguish_identical_observed_states():
    arr = panel()
    assert phase.reversals(arr[0, :, 0]) == (12, 24, 42)
    analysis = phase.compare(["train_x"], arr, separation=12, floor=0.02)
    views = analysis["views"]
    assert views["measured"]["cross_dose"]["status"] == "no_comparable_pairs"
    assert views["measured"]["dip_vs_renewed_rise"]["train_x"]["minimum_max_sd"] == 0
    for k in ("replayed", "reconstructed"):
        witness = views[k]["dip_vs_renewed_rise"]["train_x"]
        assert witness["minimum_max_sd"] > 0.5
        assert witness["rise"]["slope_range"] == [1, 1]
        assert witness["fall"]["slope_range"] == [-1, -1]
        assert (
            witness["rise"]["minute_after_onset"]
            - witness["fall"]["minute_after_onset"]
            >= 12
        )
    # The largest coordinatewise gap is invariant to changing the units.
    other = phase.compare(["train_x"], arr * 3, separation=12, floor=0.02)
    assert other["views"]["replayed"]["all"]["minimum_max_sd"] == pytest.approx(
        views["replayed"]["all"]["minimum_max_sd"]
    )


def test_withhold_sparse_or_invalid_cases():
    a = panel()
    record = phase.compare(["train_a"], a, separation=12, floor=1.1)
    assert record["dip_centers"] == {"train_a": 0}
    assert record["views"]["measured"]["all"]["status"] == "no_comparable_pairs"
    for key, sep in [("val_a", 12), ("train_a", 5)]:
        with pytest.raises(ValueError):
            phase.compare([key], a, separation=sep, floor=0.02)
    with pytest.raises(ValueError, match="decline"):
        phase.reversals(np.array([1, 2, 3, 4, 5, 4, 3]))
    a[0, :, 1] = 0
    with pytest.raises(ValueError, match="Degenerate"):
        phase.compare(["train_a"], a, separation=12, floor=0.02)


def test_dose_shifts_are_alternate_panels_and_ambiguous_slopes_withhold_feedback():
    from scripts.assess_phase_separation import panels

    duplicate = {"dose": "test", "changes": {"dip": {"predicted_change": 1.0}}}
    records = {"train_1": duplicate, "train_2": duplicate}
    first = panel()[0]
    data = {"train_1": first, "train_2": first.copy()}
    summary = panels(records, data)
    assert len(summary["panels"]) == 2
    assert all(len(p["members"]) == 1 for p in summary["panels"])
    assert summary["feedback"]["test"]["action"] == "probe_existing_memory_interaction"
    data["train_2"][0, 0] += 0.01
    with pytest.raises(ValueError, match="duplicate"):
        panels(records, data)
    witness = {k: {"minimum_max_sd": 0.02, "status": "checked"} for k in phase.VIEWS}
    assert phase.feedback([witness], missed=True)["action"] == "no_specific_request"
    witness["measured"]["status"] = "no_comparable_pairs"
    assert (
        phase.feedback([witness], missed=True)["action"] == "insufficient_slope_support"
    )
