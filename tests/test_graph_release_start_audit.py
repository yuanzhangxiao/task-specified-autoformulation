"""Check rank and trajectory separation without any hidden forecast targets."""

import numpy as np
import pytest

from scripts.graph_release import start_audit as s


def test_exact_invisibility_even_with_correlated_coordinates_and_scales():
    W = np.array([[1, 1, 2], [1, 2, 4], [1, 3, 6]], float)
    b = s.training_kernel(W)
    assert len(b) == 1
    scales = np.array([1.0, 10.0, 0.5])
    assert s.invisible(b, scales, np.array([1.0, 9.0, 18.0])) == (False, 0.0)
    assert s.invisible(b, scales, np.array([1.0, 9.0, np.nextafter(18.0, 17.0)]))[0]
    assert s.invisible(b, scales, np.array([1.0, 3.0, 7.0]))[1] == pytest.approx(
        1 / np.sqrt(400.25)
    )
    with pytest.raises(ValueError):
        s.invisible(b, np.array([1, 0, 1]), W[0])
    with pytest.raises(ValueError):
        s.training_kernel(np.array([1.0, 2.0]))


def test_hidden_state_disagreement_and_minimax_bound():
    model = {
        "equations": [
            {
                "output": "q",
                "terms": [
                    {
                        "atom": ["linear", ["q"], "lag", False],
                        "gain": 2.0,
                        "seed": [3.0],
                    }
                ],
            }
        ],
        "settings": {"duration": 2.0, "scale": {"q": 4.0}},
    }
    e = {"time": [5.0, 6.0, 7.0], "initial": {"q": 2.0}}
    result = s.separation(model, e, np.array([1.0]), 0.5, {"q": 0.0})
    candidate = result["examples"][0]
    assert candidate["signed_initial_slope_gap"] == [2.0]
    # q''+3q'-6q=0 in normalized time, q(0)=0, q'(0)=4 in physical units per s.
    t = np.arange(3) / 2
    gap = (
        4
        / np.sqrt(33)
        * (np.exp((-3 + np.sqrt(33)) * t / 2) - np.exp((-3 - np.sqrt(33)) * t / 2))
    )
    assert np.allclose(np.array(candidate["physical_effect"])[:, 0], gap)
    assert result["unit_squared_radius"] == pytest.approx(np.mean(gap**2))
    assert candidate["two_world_lower_bound"] == pytest.approx(np.mean(gap**2) / 4)
    assert (
        s.separation(model, e, np.zeros(1), 1.0, {})["status"]
        == "zero_or_unknown_scale"
    )
    model["equations"][0]["terms"][0]["atom"][0] = "cube"
    assert s.dynamics(model) is None


def test_diagnostics_track_coverage_and_refuse_forecast_outcomes():
    train = [
        {
            "targets": {"z": [0.25, 0.1]},
            "inputs": {"a": [0, 1], "b": [0, 2], "c": [0, 0]},
        }
    ]
    event = {
        "initial": {"z": 0.251},
        "time": [0, 1],
        "inputs": {},
        "auxiliaries": {},
        "covariates": {},
    }
    item = {"route": "abstain"}
    r = s.audit(item, train, {"n": event})
    assert r["events"]["n"]["outside_start_span"]
    assert r["linked_inputs"] == [{"first": "a", "second": "b", "multiplier": "2"}]
    with pytest.raises(ValueError, match="exogenous"):
        s.audit(item, train, {"n": event | {"targets": {"z": [0.25, 0.1]}}})
    train[0]["inputs"]["b"][0] = 1e-20
    assert s.linked(train) == []
