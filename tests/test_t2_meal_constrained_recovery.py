"""Exercise bounded coefficient calibration, its causal forecast and its safeguards."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_meal_constrained_recovery as cal
from tests.test_t2_meal_history_fits import _events


def test_projection_in_physical_units_and_feasible_initial_point():
    # A single log basis can change the late level while preserving the start.
    b = np.array([[10.0, 10.0, 10.0]])
    x = np.array([[[0.0], [0.5], [1.0]]])
    task = cal._Problem(b, np.zeros_like(b), x)
    task.level(0, 2, 12.1, 13.0, "endpoint")
    task.physical.append((0, 2, 0, 1, 0.5, 1.0, 4.0))
    z, iters, lv, pv, _ = task.solve(np.zeros(1), 50)
    pred, _ = task.active(z)
    assert iters <= 50 and lv < cal.FEASIBILITY_TOL and pv < cal.FEASIBILITY_TOL
    assert pred[0, 2] == pytest.approx(12.1)
    assert 1 <= pred[0, 2] - pred[0, :2].mean() <= 4
    # A noneditable low or initial concentration can be fixed correctly.
    task.level(0, 0, 12, 14, "endpoint")
    _, _, lv, pv, message = task.solve(z, 20)
    assert lv is pv is None and "Infeasible" in message


def test_cut_constrains_unsupported_reversals_only_after_a_failed_replay():
    p = np.array([[10.0, 18.0, 11.0, 24.0]])
    task = cal._Problem(p, np.zeros_like(p), np.arange(4.0).reshape(1, 4, 1))
    task.segments = [(0, 0, 3, True)]
    assert task.cut(p, set()) == 0
    assert task.cut(p, {0}) == 1
    assert task.cuts == {(0, 1, 2)}
    assert task.cut(p, {0}) == 0
    z, _, lv, _, _ = task.solve(np.zeros(1), 30)
    assert lv <= cal.FEASIBILITY_TOL
    constrained, _ = task.active(z)
    assert constrained[0, 2] / constrained[0, 1] >= 1 - 1.5 / 18 - 1e-8


def test_unchanged_model_in_empty_meal_cohort_and_strict_training_roles():
    parent, rest, _ = _events()
    parent = deepcopy(parent)
    parent["parent"]["fit_ids"] = [rest["trajectory_id"]]
    original = cal.local.fit(parent, [rest], 96)
    result = cal.fit(original, [rest])
    assert result["constraint_audit"]["selected_changes"] is False
    assert result["constraint_audit"]["projection_iterations"] == 0
    assert all(result[key] == val for key, val in original.items())
    damaged = deepcopy(rest)
    for arr in damaged["targets"].values():
        arr[1:] = np.nan
    for k, forecast in cal.local.predict(result, rest).items():
        np.testing.assert_equal(forecast, cal.local.predict(result, damaged)[k])
    for illegal in ([rest, rest], [rest | {"trajectory_id": "val_0"}], []):
        with pytest.raises(ValueError, match="training"):
            cal.fit(original, illegal)
    with pytest.raises(ValueError, match="size-96"):
        cal.fit(original | {"size": 12}, [rest])


def test_forecast_with_constrained_coefficients_only_uses_permitted_inputs():
    p, rest, meal = _events()
    rows = [rest, meal]
    old = cal.local.fit(p, rows, 96)
    ep = cal.fit(old, rows)
    assert all(
        ep[k] == old[k] for k in ("reference", "centers", "width", "scale", "fit_ids")
    )
    assert ep["constraint_audit"]["projection_iterations"] <= cal.MAXITER
    assert ep["constraint_audit"]["additional_disposal_solves"] <= cal.MAX_ROUNDS
    external = deepcopy(meal)
    external["trajectory_id"] = "forecast_unknown"
    external["targets"] = {
        k: [v[0]] for k, v in external["targets"].items() if k in ("Gp", "I")
    }
    for k, v in cal.local.predict(ep, external).items():
        np.testing.assert_equal(v, cal.local.predict(ep, meal)[k])
        assert v.min() >= 0
