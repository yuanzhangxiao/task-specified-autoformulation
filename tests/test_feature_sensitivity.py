"""Analytic checks for scaled, joint prediction and feature sensitivities."""

import json

import numpy as np
import pytest

from autoformalism.research.feature_sensitivity import RADIUS, diagnose


def _probe(j, f, error, **flags):
    data = diagnose(
        ["gain", "hidden_initial"],
        j,
        f,
        error,
        **({"unreliable": [], "at_bounds": []} | flags),
    )
    json.dumps(data, allow_nan=False)
    return data


def test_compensating_initial_cannot_independently_repair_feature():
    data = _probe([[1, 1]], [[1, 1]], [0.08])
    assert data["rank"] == 1 and data["status"] == "local_screen"
    assert data["requires_nonlinear_replay"]
    for column in data["columns"].values():
        assert column["prediction_rms"] == pytest.approx(1)
        assert column["after_nuisance_rms"] < 1e-12
    direct, guarded = data["tradeoffs"].values()
    assert direct["direction"] == pytest.approx(
        {"gain": -0.04, "hidden_initial": -0.04}
    )
    assert direct["feature_rms_after"] < 1e-12
    assert guarded["prediction_change_rms"] == pytest.approx(0.04)
    assert guarded["feature_rms_after"] == pytest.approx(0.04)


def test_perturbation_stays_local_and_is_invariant_to_repeating_all_readings():
    for count in (1, 20):
        data = _probe([[1, 0], [0, 1]] * count, [[3, -4]], [-3])
        assert data["rank"] == 2
        for column in data["columns"].values():
            assert column["after_nuisance_rms"] == pytest.approx(1 / np.sqrt(2))
        for step in data["tradeoffs"].values():
            assert step["step_norm"] == pytest.approx(RADIUS)
            assert step["feature_rms_after"] == pytest.approx(2.5)
            assert step["direction"] == pytest.approx(
                {"gain": 0.06, "hidden_initial": -0.08}
            )


@pytest.mark.parametrize("reason", ["unreliable", "at_bounds"])
def test_projection_and_directions_exclude_flagged_coordinates(reason):
    data = _probe([[1, np.nan]], [[2, 1]], [-0.1], **{reason: ["hidden_initial"]})
    assert data["status"] == "restricted_screen" and data["active"] == ["gain"]
    assert data["columns"]["gain"]["after_nuisance_rms"] == 1
    assert data["tradeoffs"]["feature_only"]["direction"] == pytest.approx(
        {"gain": 0.05}
    )
    no_moves = _probe(
        [[1, 1]], [[2, 1]], [-0.1], at_bounds=["gain"], unreliable=["hidden_initial"]
    )
    assert no_moves["status"] == "no_free_directions" and "rank" not in no_moves


def test_zero_derivative_and_unresolved_derivative_are_distinct():
    zero = _probe([[1, 1], [0, 1e-13]], [[0, 0]], [1])
    assert zero["rank"] == 1
    assert zero["tradeoffs"]["feature_only"]["step_norm"] == 0
    bad = _probe([[np.nan, 1]], [[1, 1]], [1])
    assert bad["status"] == "unresolved" and "tradeoffs" not in bad


def test_inconsistent_shapes_or_names_rejected():
    for args in (
        ([], [[1, 1]], [1]),
        ([[1]], [[1, 1]], [1]),
        ([[1, 1]], [[1]], [1]),
        ([[1, 1]], [[1, 1]], [[1]]),
    ):
        with pytest.raises(ValueError, match="aligned"):
            _probe(*args)
    with pytest.raises(ValueError, match="aligned"):
        _probe([[1, 1]], [[1, 1]], [1], at_bounds=["unknown"])
