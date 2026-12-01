"""Check protected fitting, observed-source causality and routing of absorbed meal."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import run_t2_sequence_revision as seq
from scripts import t2_meal_state_feedback as feedback
from scripts import t2_meal_transit_revision as transit


@pytest.fixture
def rows_parent():
    t = np.arange(181.0)
    z = np.zeros_like(t)
    row = {
        "trajectory_id": "train_rest",
        "time": t,
        "inputs": {seq.base.MEAL: z.copy(), seq.base.INFUSION: z},
        "auxiliaries": {"Gt": 110 + z, "EGP": 1.4 + z, "Uii": 1 + z},
        "targets": {"Gp": 150 + z, "I": 18 + z, "U": 3 + z},
    }
    meal = deepcopy(row)
    meal["trajectory_id"] = "train_meal"
    for start in (12, 85):
        meal["inputs"][seq.base.MEAL][start : start + 12] = 1.5
        response = np.maximum(0, t - start) / 22
        pulse = response**2 * np.exp(-response)
        for n, scale in (("I", 80), ("Gp", 65), ("U", 2)):
            meal["targets"][n] += scale * pulse
        meal["auxiliaries"]["Gt"] += 15 * pulse
    rows = [row, meal]
    ep = seq.base.fit(rows, "glucose_suppression", 0, 1, substeps=2)
    return rows, {"parent": ep, "choice": None, "calibration": None}


@pytest.mark.parametrize("family", [transit, feedback])
def test_causal_nested_and_untreated(rows_parent, family):
    rows, original = rows_parent
    model = family.fit(original, rows, budget=1)
    assert model["nfev"] == 1
    for row in rows:
        baseline = seq.predict(original, row)
        for n, p in family.predict(model, row).items():
            np.testing.assert_allclose(p, baseline[n], atol=1e-11, rtol=1e-11)
    if family is transit:
        model["parameters"].update(
            {"early_secretion": 0.4, "log_tau_first": np.log(8.0)}
        )
    else:
        model["parameters"][0] = 0.5
    actual = family.predict(model, rows[1])
    assert max(abs(actual["I"] - seq.predict(original, rows[1])["I"])) > 0.001
    for n, p in family.predict(model, rows[0]).items():
        np.testing.assert_allclose(p, seq.predict(original, rows[0])[n], atol=1e-11)
    poisoned = deepcopy(rows[1])
    for y in poisoned["targets"].values():
        y[1:] = np.nan
    poisoned["auxiliaries"]["Gt"][60:] += 20
    poisoned["inputs"][seq.base.MEAL][60:] += 3
    for n, p in family.predict(model, poisoned).items():
        np.testing.assert_allclose(p[:60], actual[n][:60], atol=1e-11)
        assert np.min(p) >= 0


@pytest.mark.parametrize("family", [transit, feedback])
def test_refuse_mismatched_cohort_or_budget(rows_parent, family):
    rows, original = rows_parent
    with pytest.raises(ValueError, match="training"):
        family.fit(original, [rows[1]])
    with pytest.raises(ValueError, match="training"):
        family.fit(original, [rows[0], rows[1] | {"trajectory_id": "validation_fake"}])
    with pytest.raises(ValueError, match="budget"):
        family.fit(original, rows, budget=False)


def test_fitted_feedback_preserves_three_target_errors_and_budget(rows_parent):
    rows, parent = rows_parent
    ep = feedback.fit(parent, rows, budget=12)
    assert 1 <= ep["nfev"] <= 12
    before, after = [
        [forecaster(m, r) for r in rows]
        for forecaster, m in ((seq.predict, parent), (feedback.predict, ep))
    ]
    for n in ("Gp", "I", "U"):
        b, a = [
            np.mean(
                [
                    (pred[n][1:] - r["targets"][n][1:]) ** 2
                    for r, pred in zip(rows, curves, strict=True)
                ]
            )
            for curves in (before, after)
        ]
        assert a <= b + 1e-8
    with pytest.raises(ValueError, match="coefficients"):
        feedback.predict(ep | {"parameters": [float("nan")]}, rows[0])


def test_transit_rejects_negative_supplied_meal(rows_parent):
    rows, parent = rows_parent
    ep = transit.fit(parent, rows, budget=1)
    wrong = deepcopy(rows[1])
    wrong["inputs"][seq.base.MEAL][10] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        transit.predict(ep, wrong)
