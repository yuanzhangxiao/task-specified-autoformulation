"""Synthetic post-hoc checks using unrestricted signed coefficients."""

import numpy as np
import pytest

from scripts import audit_readout_lags as audit


def test_weighted_witness_can_rule_out_individually_feasible_events():
    a = np.ones((2, 4, 1))
    y = np.array([[0.0] * 4, [2.0] * 4])
    caps = np.array([0.01, 2.56])
    # Each event admits an exact fit. The uniform bound is also inconclusive.
    result = audit.witness(a, y, caps)
    assert result["kind"] == "mixture"
    w = np.array(result["weights"])
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    assert result["lower"] == pytest.approx(4 * w[0] * w[1])
    assert result["gap"] > 0.1
    assert audit.witness(a, y, np.array([1.0, 1.0])) is None
    assert audit.witness(a, y, np.zeros(2))["kind"] == "uniform"


def test_single_event_and_roundoff_allowance():
    a = np.ones((2, 2, 1))
    y = np.array([[-1, 1], [0, 0]], float)
    caps = np.array([0.5, 10.0])
    result = audit.witness(a, y, caps)
    assert result["kind"] == "single"
    assert result["weights"] == [1.0, 0.0]
    assert result["lower"] == pytest.approx(1.0)
    caps[0] = 1 - audit.pilot.policy.TOLERANCE - audit.BUFFER / 2
    assert audit.witness(a, y, caps) is None


def test_rank_failure_or_bad_mixture_never_proves_exclusion(monkeypatch):
    a = np.ones((2, 4, 2))
    y = np.array([[0.0] * 4, [2.0] * 4])
    assert audit.witness(a, y, np.zeros(2)) is None
    monkeypatch.setattr(audit, "_mixture", lambda *args: np.array([-1.0, 2.0]))
    assert audit.witness(a[:, :, :1], y, np.array([0.01, 2.56])) is None
    with pytest.raises(ValueError, match="Invalid"):
        audit.witness(a, y, np.array([0.0, np.nan]))


def test_saved_lag_cannot_be_excluded():
    points = [{"tau": 3, "kind": "uniform"}, {"tau": 7}, {"tau": 9}]
    out = audit._check_saved(points, 7)
    assert out["unknown"] == [9] and out["excluded"] == points[:1]
    assert audit._check_saved(points, None)["unknown"] == [7, 9]
    for bad in (3, 8):
        with pytest.raises(ValueError, match="saved lag"):
            audit._check_saved(points, bad)
