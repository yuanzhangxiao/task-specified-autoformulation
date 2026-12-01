"""Check physically bounded rollouts and the optional causal infusion interaction."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import t2_meal_curve_guard as guard
from tests.test_t2_meal_history_fits import _events


def test_separation_adds_exact_clipped_concentration_bound_and_accepts_it():
    # A 5-unit error cap around 12 permits [7,17], applied in log coordinates.
    p = np.array([[10.0, 10.0, 25.0]])
    base = np.ones_like(p) * 10
    raw = np.log(p / base)
    b = np.array([[[0.0], [0.0], [1.0]]])
    task = guard.calibration._Problem(base, raw, b)
    knots = set()
    obs = np.array([[10.0, 10.0, 12.0]])
    assert guard._envelope(task, p, obs, 5.0, knots) == 1
    assert knots == {(0, 2)}
    assert guard._envelope(task, p, obs, 5.0, knots) == 0
    z, _, lv, _, _ = task.solve(np.zeros(1), 15)
    actual, _ = task.active(z)
    assert abs(actual - obs).max() <= 5 + 1e-7
    assert lv <= 1e-7


def test_bounded_source_fit_retains_no_meal_and_forbids_validation():
    p, rest, meal = _events()
    ep = guard.local.fit(p, [rest, meal], 96)
    out = guard.fit(ep, [rest, meal])
    audit = out["curve_guard_audit"]
    for k, v in audit["selected_fit_nmse"].items():
        assert v <= audit["source_fit_nmse"][k] + 1e-12
    assert (
        audit["selected_worst_insulin"]["error"]
        <= audit["source_worst_insulin"]["error"] + guard.ERROR_TOL
    )
    assert all(
        out[k] == ep[k]
        for k in ("centers", "scale", "size", "width", "reference", "fit_ids")
    )
    for k, v in guard.predict(ep, rest).items():
        np.testing.assert_equal(v, guard.predict(out, rest)[k])
    assert guard.fixed_endpoint(out) is out
    with pytest.raises(ValueError, match="training"):
        guard.fit(ep, [meal | {"trajectory_id": "val_000"}, rest])
    with pytest.raises(ValueError, match="training"):
        guard.fit(ep, [rest, rest])
    assert set(audit["branches"]) == {"fixed96"}


def test_positive_nested_infusion_response_starts_after_both_inputs_and_is_causal():
    p, rest, meal = _events()
    ep = guard.local.fit(p, [meal, rest], 96)
    extended = ep | {
        "meal_infusion_coefficients": [0.12, 0.04, -0.02],
        "fixed96_coefficients": {k: ep[k] for k in ("alpha", "beta")},
    }
    arm = deepcopy(meal)
    arm["inputs"][guard.local.hist.sequence.base.INFUSION][70:73] = 1.0
    no_meal = deepcopy(arm)
    no_meal["inputs"][guard.local.hist.sequence.base.MEAL][:] = 0
    for unchanged in (meal, no_meal):
        for k, v in guard.predict(ep, unchanged).items():
            np.testing.assert_allclose(
                guard.predict(extended, unchanged)[k], v, atol=1e-12
            )
    p0 = guard.predict(ep, arm)
    p1 = guard.predict(extended, arm)
    np.testing.assert_allclose(p0["I"][:70], p1["I"][:70], atol=1e-12)
    assert max(abs(p1["I"][71:] - p0["I"][71:])) > 0.01
    for k, v in guard.predict(guard.fixed_endpoint(extended), arm).items():
        np.testing.assert_allclose(v, p0[k], atol=1e-12)
    del arm["targets"]["U"]
    for y in arm["targets"].values():
        y[1:] = np.nan
    for k, v in guard.predict(extended, arm).items():
        np.testing.assert_equal(v, p1[k])
        assert min(v) >= 0
    with pytest.raises(ValueError, match="infusion"):
        guard.predict(extended | {"meal_infusion_coefficients": [np.nan] * 3}, meal)
