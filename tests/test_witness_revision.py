import json

import numpy as np
import pytest

from autoformalism.research.witness_revision import (
    Edit,
    edits,
    expand_and_rank,
    peak_witness,
    support,
)


def pulse_curve(peaks):
    time = np.arange(0, 101, dtype=float)
    curve = sum(
        (
            height * np.maximum(0, 1 - abs(time - center) / 3)
            for center, height in peaks
        ),
        np.zeros_like(time),
    )
    return curve


def witness(observed_peaks, predicted_peaks, **kwargs):
    return peak_witness(
        np.arange(101),
        pulse_curve(observed_peaks),
        pulse_curve(predicted_peaks),
        onset=kwargs.get("onset", 0),
        timing=kwargs.get("timing", 3),
        height=kwargs.get("height", 6),
        prominence=kwargs.get("prominence", 10),
    )


def test_shallow_and_extra_are_separate_signed_witnesses():
    actual = [(20, 24), (60, 12)]
    forecast = [(8, 14), (20, 24), (60, 8)]
    result = witness(actual, forecast)
    assert result["counts"] == {
        "extra": 1,
        "missing": 0,
        "shallow": 1,
        "mistimed": 0,
        "height": 0,
    }
    assert result["matches"][1]["issues"] == ["shallow"]
    assert result["extra_peaks"][0]["time"] == 8
    assert result["loss"] == pytest.approx((1.4 + 0.2) / 2)
    assert not result["passed"]
    assert witness(actual, forecast, onset=12)["counts"]["extra"] == 0
    assert witness(actual, actual)["passed"]
    json.dumps(result, allow_nan=False)


def test_loss_identifies_missing_shift_and_amplitude_and_ignores_noise():
    missing = witness([(20, 24)], [(10, 2)])
    assert missing["matches"][0]["predicted"] is None
    assert missing["loss"] == 1
    assert missing["counts"]["missing"] == 1

    shift = witness([(20, 30)], [(26, 30)])
    assert shift["matches"][0]["issues"] == ["mistimed"]
    assert shift["loss"] == pytest.approx(1)

    wrong_height = witness([(20, 18)], [(20, 32)])
    assert wrong_height["matches"][0]["issues"] == ["height"]
    assert wrong_height["loss"] == pytest.approx(14 / 6 - 1)
    assert witness([], [(60, 5)])["loss"] == 0


def test_matching_preserves_order_and_uses_physical_time():
    result = peak_witness(
        [0, 0.1, 1, 5, 7, 8, 9],
        [0, 5, 0, 0, 5, 0, 0],
        [0, 0, 5, 0, 0, 5, 0],
        onset=0,
        prominence=3,
        timing=1,
        height=1,
    )
    assert result["passed"] and result["loss"] == 0
    assert [m["predicted"]["time"] for m in result["matches"]] == [1, 8]


@pytest.mark.parametrize(
    ("time", "curve", "prominence"),
    [
        ([1, 0], [0, 1], 1),
        ([0, 1], [1], 1),
        ([0, 1], [0, np.nan], 1),
        ([0, 1], [0, 1], 0),
    ],
)
def test_bad_evidence_is_rejected(time, curve, prominence):
    with pytest.raises(ValueError):
        peak_witness(
            time, curve, curve, onset=0, prominence=prominence, timing=1, height=1
        )


def test_typed_operations_nest_the_parent_and_have_canonical_keys():
    sources = {"x": np.array([0, 1.0, 2]), "y": np.array([0, 3.0, 2])}
    initial = edits(sources, [{"passed": False}], level=0)
    both = edits(reversed(sources), [{"passed": False}])
    assert [e.key for e in initial] == ["saturate:x", "saturate:y"]
    assert [e.key for e in both] == ["saturate:x", "saturate:y", "gate:x:y", "gate:y:x"]
    assert edits(sources, [{"passed": True}]) == ()
    for edit in both:
        np.testing.assert_allclose(edit.apply(sources, 0), sources[edit.source])
        assert np.all(edit.apply(sources, edit.bounds[0]) >= 0)
    np.testing.assert_allclose(initial[0].apply(sources, 2), [0, 1 / 3, 2 / 5])
    np.testing.assert_allclose(both[2].apply(sources, -1), [0, 0.25, 2 / 3])
    with pytest.raises(ValueError):
        both[2].apply({"x": sources["x"], "y": [-2, 1, 0]}, -1)
    with pytest.raises(ValueError):
        both[2].apply(sources, 3)
    with pytest.raises(ValueError):
        Edit("gate", "x", "x")


def test_support_uses_paired_events_and_refuses_numerical_ties():
    decision = support([3, 2, 1], [0, 1, 1.1])
    assert decision["supported"] and decision["wins"] == 2 and decision["losses"] == 1
    assert not support([3, 2, 1], [0, 2.1, 1.1])["supported"]
    assert not support([1], [1 - 1e-15])["supported"]
    with pytest.raises(ValueError):
        support([0, 1], [0])


def test_unary_stage_early_exit_and_no_evidence_abstention():
    calls = []

    def profile(edit):
        calls.append(edit.key)
        return {"support": {"supported": True}, "rank": 0, "resolved": True}

    result = expand_and_rank(["v", "u"], [{"passed": False}], profile, width=1)
    assert calls == ["saturate:u", "saturate:v"]
    assert result["shortlist"] == ["saturate:u"] and not result["expanded_family"]
    assert "clears" in result["reason"]
    calls.clear()
    result = expand_and_rank(["u"], [{"passed": True}], profile)
    assert not calls and not result["shortlist"]


def test_failed_unary_triggers_generated_binary_and_retains_supported_alternatives():
    def profile(edit):
        useful = edit.key in ("saturate:a", "gate:b:a", "gate:a:b")
        return {
            "support": {"supported": useful},
            "rank": [0, 1],
            "resolved": edit.key == "gate:b:a",
        }

    result = expand_and_rank(["b", "a"], [{"passed": False}], profile)
    assert result["stages"][0]["shortlist"] == ["saturate:a"]
    assert result["expanded"] == ["gate:a:b", "gate:b:a"]
    assert result["shortlist"] == ["gate:b:a", "saturate:a"]
    assert result["expanded_family"]
    json.dumps(result, allow_nan=False)


def test_controller_abstains_when_no_eligible_edit_or_support():
    def unsupported(_):
        return {"support": {"supported": False}, "resolved": False, "rank": 0}

    result = expand_and_rank(["u", "v"], [{"passed": False}], unsupported)
    assert result["expanded_family"] and not result["shortlist"]
    assert result["reason"] == "Bounded grammar exhausted"
    assert (
        expand_and_rank([], [{"passed": False}], unsupported)["reason"]
        == "No eligible source"
    )
    with pytest.raises(ValueError):
        expand_and_rank([], [{"passed": False}], unsupported, width=0)
