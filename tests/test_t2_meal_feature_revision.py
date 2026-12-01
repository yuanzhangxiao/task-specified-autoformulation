"""Causality, admission and cohort tests for the fold-guided meal revisions."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import run_t2_meal_feature_revision as study
from scripts import t2_meal_feature_revision as revision
from tests.test_t2_meal_response_capacity import small_events


def test_filter_recovers_constant_and_changes_at_only_past_sources():
    x = np.ones((1, 31))
    x[:, 20:] = 2
    level, *rest = revision.filter_columns(x, (5.0, 20.0), 1.0)
    np.testing.assert_array_equal(level, x)
    for v in rest:
        np.testing.assert_allclose(v[:, :20], 0, atol=1e-12)
    assert all(v[0, 20] > 0 for v in rest)


def test_forecast_uses_initials_and_past_sources_and_keeps_no_meal_response():
    rows, parent = small_events()
    base = study.earlier.local.fit(parent, rows, 12)
    endpoint = revision.fit(base, rows, "joint", "fitted", "regular")
    np.testing.assert_equal(endpoint["linear_solves"], 2)
    for k, v in revision.predict(endpoint, rows[0]).items():
        np.testing.assert_allclose(
            v, study.earlier.local.predict(base, rows[0])[k], atol=1e-10
        )
    before = revision.predict(endpoint, rows[1])
    changed = deepcopy(rows[1])
    for x in changed["targets"].values():
        x[1:] = np.nan
    changed["auxiliaries"]["Gt"][91:] += 5
    for k, v in revision.predict(endpoint, changed).items():
        np.testing.assert_allclose(v[:91], before[k][:91], atol=1e-9)
        assert np.all(np.isfinite(v)) and v.min() >= 0
    for bad in (
        rows[:1],
        [*rows, rows[0]],
        [rows[1] | {"trajectory_id": "test_001"}, rows[0]],
    ):
        with pytest.raises(ValueError, match="cohort"):
            revision.fit(base, bad, "recovery", "fitted", "weak")
    with pytest.raises(ValueError, match="coefficients"):
        revision.predict(endpoint | {"beta": []}, rows[1])


def test_development_failures_nominate_only_the_applicable_modes():
    evidence = {"fit": {"train_a": ["endpoint"]}, "selection": {"train_b": []}}
    assert study.nominate(evidence) == ["recovery"]
    evidence["selection"]["train_b"] = ["peak_list"]
    assert study.nominate(evidence) == ["peak", "recovery", "joint"]
    assert study.nominate({"fit": {}, "selection": {"train_c": []}}) == []
    record = {
        "meal_count": 1,
        "checks": {"timing": True, "rise": False, "endpoint": True},
        "all_prominent_peaks": False,
    }
    assert study.missing(record) == ["rise", "peak_list"]


def test_selection_protects_selection_and_fit_outputs_and_favors_completed_meals():
    target = dict.fromkeys(study.prior.base.TARGETS, 1.0)
    s = {
        "target_nmse": target,
        "complete": 1,
        "failed_checks": 3,
        "nmse": 1.0,
        "meal_nmse": 1.0,
    }
    table = {
        "baseline": {"fit": s, "selection": s},
        "fast": {"fit": s, "selection": s | {"meal_nmse": 0.9}},
        "slow": {"fit": s, "selection": s | {"complete": 2}},
        "invalid": {
            "fit": s | {"target_nmse": target | {"I": 2.0}},
            "selection": s | {"complete": 3},
        },
    }
    name, reasons = study.select(table, {"fit": target, "selection": target})
    assert name == "slow" and reasons["invalid"] == ["fit.I"]
    table["slow"]["selection"] = table["slow"]["selection"] | {"nmse": 1.1}
    assert study.select(table, {"fit": target, "selection": target})[0] == "fast"
