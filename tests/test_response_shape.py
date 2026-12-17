"""Check matched response landmarks, orientation and analytic feature derivatives."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import discovery_checks, fit_contrasts
from autoformalism.research import response_shape as shape
from autoformalism.research.staged_fit_search import Search
from tests.test_candidate_fitting import _case

MEASURED = [0, 6, 8, 10, 4, -1, -3, 0]
SLOW = [0, 1, 3, 5, 4, 3, 1, -1]


def _example(truth=MEASURED, predicted=SLOW, *, sign=1, required=True):
    contract, spec, train = _case()
    if not required:
        contract["required_inputs"] = []
    # Two matched controls and one rare input, using an uneven time grid.
    n = len(truth)
    curves = []
    for index, row in enumerate(train):
        exposed = index == 2
        row["time"] = [i * i for i in range(n)]
        row["targets"] = {"y": [15 + sign * v * exposed for v in truth]}
        row["inputs"] = {
            "d": [0] * n,
            "u": [0, int(exposed)] + [0] * (n - 2),
            "v": [0] * n,
        }
        curves.append(
            {
                "trajectory_id": row["trajectory_id"],
                "time": row["time"].copy(),
                "observed": deepcopy(row["targets"]),
                "predicted": {"y": [15 + sign * v * exposed for v in predicted]},
            }
        )
    engine = Search(contract, spec, train, {"unused_inputs": [], "fixed": {}}, 100)
    reference = {
        "contrasts": fit_contrasts.assess(contract, train, curves, engine.scales),
        "events": {
            r["trajectory_id"]: discovery_checks.error([r], engine.scales)[1]
            for r in curves
        },
    }
    errors = (
        np.concatenate([a["predicted"]["y"] for a in curves]) - engine.obs
    ) / engine.scale[:, None]
    return engine, reference, curves, errors


@pytest.mark.parametrize("sign", [-1, 1])
def test_recover_oriented_shape_and_missing_reversal(sign):
    e, ref, curves, errors = _example(sign=sign)
    result = shape.assess(ref, curves)
    assert result["status"] == "mismatch" and not result["causal_attribution"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert shape.assess(ref, curves[::-1]) == result
    # Each of the five phases gets the same total weight.
    expected = np.mean(
        [(0.5**2 + 0.5**2) / 2, 0.5**2, 0, 0.4**2, (0.4**2 + 0.1**2) / 2]
    )
    assert result["loss"] == pytest.approx(expected)
    assert len(result["pairs"]) == 2
    for pair in result["pairs"]:
        assert pair["rise_and_slow_recovery"]
        assert pair["observed_half_time"] == 16
        assert pair["observed_reversal_time"] == 25
        assert pair["predicted_reversal_time"] == 49
        assert pair["flags"] == [
            "weak_rise",
            "weak_peak",
            "slow_recovery",
            "late_reversal",
        ]
        assert pair["off_event_nmse"] == pair["other_events_nmse"] == 0
    op = shape.operator(e, ref)
    assert np.mean(op(errors[..., None]) ** 2) == pytest.approx(expected)


def test_wrong_sign_does_not_count_as_a_predicted_reversal():
    _, ref, curves, _ = _example(predicted=[0] + [-1] * (len(MEASURED) - 1))
    pair = shape.assess(ref, curves)["pairs"][0]
    assert pair["predicted_reversal_time"] is None
    assert pair["predicted_half_time"] is None
    assert "slow_recovery" not in pair["flags"]


def test_linear_operator_carries_the_same_landmarks_through_tangents():
    e, ref, curves, errors = _example()
    op = shape.operator(e, ref)
    tangent = np.random.default_rng(20).normal(size=errors.shape)
    values = op(np.stack([errors, tangent], axis=-1))
    delta = 1e-6 * tangent[..., None]
    derivative = (op(errors[..., None] + delta) - op(errors[..., None] - delta)) / 2e-6
    np.testing.assert_allclose(values[:, 1:], derivative, rtol=1e-7, atol=1e-9)
    # Training controls provide the comparison, even when their own loss is zero.
    controls = np.zeros_like(errors)
    controls[:, 1 : len(curves[0]["time"])] = 1
    assert np.any(op(controls[..., None]))
    with pytest.raises(ValueError, match="axes"):
        op(errors)
    e.train[0]["inputs"]["u"][1] = 2
    with pytest.raises(ValueError, match="matching training"):
        shape.operator(e, ref)


@pytest.mark.parametrize(
    "truth", [[0, 4], [0, 6, 5, 4], [0, 6, -2], [0, 0, 1, 2], [0, 1, 3, 1, 0]]
)
def test_missing_phases_are_omitted_and_gain_error_is_not_delay(truth):
    e, r, c, _ = _example(truth, truth)
    assert shape.assess(r, c)["status"] == "adequate"
    assert shape.assess(r, c)["loss"] == 0
    e, r, c, errors = _example(truth, [x * 2 for x in truth])
    result = shape.assess(r, c)
    for pair in result["pairs"]:
        assert pair["flags"] == ["excess_peak"]
        assert not pair["rise_and_slow_recovery"]
    assert np.mean(shape.operator(e, r)(errors[..., None]) ** 2) == pytest.approx(
        result["loss"]
    )


@pytest.mark.parametrize(("truth", "required"), [([0, 0, 0], True), (MEASURED, False)])
def test_no_signal_or_no_requirement_does_not_create_shape_evidence(truth, required):
    e, ref, curves, _ = _example(truth, truth, required=required)
    result = shape.assess(ref, curves)
    assert result["status"] == "no_evidence" and result["loss"] is None
    assert shape.operator(e, ref) is None


@pytest.mark.parametrize("bad", ["eval", "duplicate", "time", "nonfinite", "stale"])
def test_reject_foreign_or_inconsistent_replay(bad):
    _, ref, curves, _ = _example()
    if bad == "eval":
        curves[2]["trajectory_id"] = "validation_001"
    if bad == "duplicate":
        curves.append(curves[0])
    if bad == "time":
        curves[2]["time"][1] += 1
    if bad == "nonfinite":
        curves[2]["predicted"]["y"][1] = np.nan
    if bad == "stale":
        curves[2]["predicted"]["y"][3] = 0
    with pytest.raises(ValueError):
        shape.assess(ref, curves)
