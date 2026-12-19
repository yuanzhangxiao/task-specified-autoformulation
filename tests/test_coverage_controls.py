"""Audit the control generator and its numerical likelihood certificate."""

import json

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from scripts import coverage_controls as control


def test_likelihood_bound_on_all_rows_including_tiny_singular_values():
    # The nonzero second axis will fall below the numerical rank threshold.
    means = np.array([[1.0, 0], [1.0, 2e-16], [-1.0, 0]])
    y = np.array([[0, 10.0], [1.0, 0], [1.0, 0.1], [-1.0, 0]])
    for k in (0, 1):
        upper, shift, rank, residual = control._bounds(means, y, k)
        assert rank == 1 and residual > 0
        full = shift[:, None] - 0.5 * cdist(y, means, "sqeuclidean")
        assert np.all(full <= upper)
    with pytest.raises(ValueError, match="Prefix"):
        control._bounds(means, y, 2)


def test_control_search_preserves_joint_decisions_and_limits_work():
    result = control.simulate(200)
    assert result == json.loads(json.dumps(control.simulate(200), allow_nan=False))
    assert result["decisions"][1]["exhaustive"] == result["full"]
    assert not any(d["ties"] for d in result["decisions"])
    assert result["rank"] == 5 and result["dimension"] == 130
    assert result["wrong"] + result["correct"] == result["n"]
    first, second = result["scans"]["0"], result["scans"]["2"]
    assert second["mean_evaluated"] < first["mean_evaluated"] / 2
    for scan in result["scans"].values():
        assert scan["max_claim_error"] <= scan["max_tv"] + 1e-12
        assert scan["max_tv"] <= scan["max_error_bound"] + 1e-12
        assert scan["max_error_bound"] <= result["tolerance"]
        certified = scan["certified"]
        assert certified["issued"] <= result["full"]["issued"]
        assert certified["mean_posterior_risk"] <= certified["mean_risk_bound"] + 1e-12
        assert certified["mean_risk_bound"] <= result["threshold"]
        assert certified["false_flags"] + certified["true_flags"] == certified["issued"]


def test_guard_rejects_wrong_weights_and_handles_empty_reviews(monkeypatch):
    assert (
        control._flags(np.ones(3), np.ones(3), np.ones(3, bool))["empirical_risk"]
        is None
    )
    with pytest.raises(ValueError, match="positive"):
        control.simulate(0)

    def unreliable(*args):
        return {"weights": [0.0] * len(args[0]), "error_bound": 0, "indices": []}

    monkeypatch.setattr(control, "bounded_scan", unreliable)
    with pytest.raises(ValueError, match="certificate failed"):
        control.simulate(10)


def test_guard_inherits_exclusion_control_from_common_witness():
    r = control.simulate(50)
    for g in r["guards"].values():
        assert g["combined_false"] <= g["false_flags"] <= g["true_row_lost"]
        assert g["combined_true"] <= g["true_flags"] <= r["wrong"]
        assert g["combined_false"] <= r["full"]["false_flags"]
        assert g["combined_true"] <= r["full"]["true_flags"]
