"""Regression checks for diagnostic combinations of two insulin forecasts."""

import numpy as np
import pytest

from scripts import audit_t2_superposed_insulin as audit


def test_sum_uses_initial_once_and_counterfactual_keeps_one_background():
    initial = 30.0
    g, a, no_meal = (np.array(x) for x in ([30, 40, 50], [30, 36, 35], [30, 32, 31]))
    weights = {
        "weighted_gated": [1, 0],
        "weighted_additive": [0, 1],
        "weighted_sum": [1, 1],
    }
    pred = audit.combine(g, a, no_meal, initial, weights)
    np.testing.assert_array_equal(pred["sum"], [30, 46, 55])
    np.testing.assert_array_equal(pred["meal_sum"], [30, 44, 54])
    for y in pred.values():
        assert y[0] == initial
    np.testing.assert_array_equal(
        audit.combine(g, a, a, initial, weights)["meal_sum"], g
    )
    with pytest.raises(ValueError, match="initial"):
        audit.excursions(g, a + 1, initial)


def test_nnls_recovers_nonoverlapping_drives_and_reports_collinearity():
    x = np.array([[0, 0], [1, 0], [0, 2]], dtype=float)
    observed = 33 + x @ [0.3, 0.8]
    result = audit.calibrate([(x, observed)])
    assert result["weighted_sum"] == pytest.approx([0.3, 0.8])
    assert result["rank"] == 2 and result["cosine"] == pytest.approx(0)
    copy = x[:, [0, 0]]
    alias = audit.calibrate([(copy, 33 + copy[:, 0])])
    assert alias["rank"] == 1 and alias["cosine"] == pytest.approx(1.0)
    assert sum(alias["weighted_sum"]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        audit.calibrate([])
