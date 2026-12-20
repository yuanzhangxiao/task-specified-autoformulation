"""Falsify a one-way differential readout even when a feedback path fits."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.graph_diagnosis.order import audit, feedback_path


def test_only_cycles_returning_through_another_state_count():
    graph = {"a": ["u", "c"], "b": ["a"], "c": ["a"], "y": ["y", "b"], "z": ["y"]}
    assert not feedback_path(graph, "y")
    assert feedback_path(graph, "a")
    graph["c"].append("y")
    assert feedback_path(graph, "y")
    with pytest.raises(ValueError):
        feedback_path(graph, "algebraic")


def test_exact_witness_and_loss_before_inputs_diverge():
    t = np.arange(4.0)
    y = [[0, 4, 5, 8], [1, 1, 0, -5], [2, 3, -3, -8]]
    u = np.zeros((3, 2, len(t)))
    u[1, 1, 2] = 1
    u[0, 0, 2] = np.nextafter(0.0, 1.0)
    row = audit(t, u, y, common_hidden=True)
    assert row["crossing"] == {
        "time": 1.0,
        "sample": 1,
        "indices": [0, 1],
        "initial": [0, 1],
        "observed": [4, 1],
        "minimum_max_abs": 1.5,
    }
    assert row["matched_groups"] == row["groups_with_different_starts"] == 1
    assert row["minimum_mse"] == pytest.approx((1.5**2 * 2) / 9)
    assert row["minimum_nmse"] == pytest.approx(0.5 / np.var(y))
    assert row["equal_start"] is None
    assert (
        audit(t, u, y, other_starts=[1, 2, 3], common_hidden=True)["matched_groups"]
        == 0
    )
    assert not audit(t, u, y, common_hidden=False)["applicable"]


def test_ties_and_pooling_are_permutation_invariant():
    y = np.array([[0, 1], [0, 3], [1, 0], [2, 1]])
    u = np.zeros_like(y)
    for rows in (y, y[::-1], y[[1, 3, 2, 0]]):
        record = audit([0, 1], u, rows, common_hidden=True)
        assert record["minimum_mse"] == pytest.approx(np.var(y[:, 1]))
        assert record["equal_start"]["minimum_max_abs"] == 1
        assert record["crossing"]["minimum_max_abs"] == 1.5
    same = audit([0, 1], u, [[1, 9]] * 4, common_hidden=True)
    assert same["equal_start"] is None and same["crossing"] is None
    assert same["minimum_nmse"] == 0 and same["groups_with_different_starts"] == 0
    assert audit([0, 1], u, u, common_hidden=True)["minimum_nmse"] is None


def test_scalar_order_and_actual_feedback_counterexample():
    t = np.linspace(0, np.pi, 21)
    u = np.zeros((3, t.size))
    y0 = np.arange(-1, 2.0)[:, None]
    # dy/dt = -y and dy/dt = z, dz/dt = -y with the same z(0)=0.
    assert audit(t, u, y0 * np.exp(-t), common_hidden=True)["crossing"] is None
    report = audit(t, u, y0 * np.cos(t), common_hidden=True)
    assert report["crossing"]["minimum_max_abs"] == pytest.approx(1.0)
    assert report["minimum_mse"] == pytest.approx(
        np.mean((y0 * np.minimum(np.cos(t[1:]), 0)) ** 2)
    )
    with pytest.raises(ValueError):
        audit(t[::-1], u, y0 * np.cos(t), common_hidden=True)
    with pytest.raises(ValueError):
        audit(t, u, u, common_hidden=True, other_starts=np.zeros(2))
    with pytest.raises(ValueError):
        audit(t, u, u + np.nan, common_hidden=True)
