"""Check necessary conditions on synthetic affine designs."""

import json

import numpy as np
import pytest

from autoformalism.research.gain_interval import assess


@pytest.mark.parametrize("sign", [-1, 1])
def test_one_event_blocks_required_contrast_after_free_offset(sign):
    x = np.array([[1.0, 1.0], [-1.0, 1.0]])
    pair = (0.5, [sign * 0.5, 0.0], 0.2)
    result = assess([[3, 3]], [x], [0.04], [pair])
    assert result["excluded"]
    assert result["pair_interval"] == pytest.approx(sorted([0.6 * sign, 1.4 * sign]))
    event = result["events"][0]
    assert event["interval"] == pytest.approx([-0.2, 0.2])
    assert event["minimum_mse"] == 0
    assert event["minimum_mse_given_pairs"] == pytest.approx(0.36)
    assert event["reason"] == "contrast_forces_event_above_cap"
    assert not assess([[3, 3]], [x], [0.36], [pair])["excluded"]


def test_nuisance_in_contrast_has_a_cost_if_seen_in_event():
    x = np.array([[1, 1], [1, -1], [2, 1], [0, 2]], dtype=float)
    b = np.array([0.2, 0.1, 0.3, -0.3])
    v = np.array([-2.5, 1.3])
    result = assess([b], [x], [0.015], [(0.2, v, 0.1)])
    assert result["excluded"]
    assert result["pair_interval"] == [None, None]
    # Independent solution by restricting to each edge via a line parameter.
    along = np.array([v[1], -v[0]]) @ x.T
    candidates = []
    for edge in [0.7, 0.9]:
        at = b + edge * x[:, 1] / v[1]
        candidates.append(np.mean((at - along * (along @ at) / (along @ along)) ** 2))
    event = result["events"][0]
    assert event["minimum_mse"] < event["cap"] < min(candidates)
    assert event["minimum_mse_given_pairs"] == pytest.approx(min(candidates))


def test_tiny_unbounded_nuisance_relaxes_pair_or_event():
    x = np.array([[1, 0], [2, 0]])
    result = assess([[0, 0]], [x], [0.0], [(0, [1, 1e-20], 0)])
    assert result["status"] == "open"
    assert result["pairs"][0]["reason"] == "nuisance_can_offset_gain"
    x = np.array([[1, 1e-20], [2, 2e-20]])
    result = assess([[0, 0]], [x], [0.0], [(0, [1, 0], 0)])
    assert result["status"] == "open"
    assert result["events"][0]["interval"] == [None, None]


def test_incompatible_shared_gain_despite_separately_attainable_caps():
    result = assess([[0], [-2]], [[[1]], [[1]]], [0.2, 0.2], [(1, [0], 0)])
    assert result["excluded"] and result["interval"] is None
    assert result["reason"] == "disjoint_gain_intervals"
    assert all(not e["excluded"] for e in result["events"])


def test_missing_direction_and_inconsistent_contrasts():
    result = assess([[1]], [[[0]]], [0.1], [])
    assert result["excluded"]
    assert result["events"][0]["reason"] == "event_floor_above_cap"
    for pairs in [[(0, [0], 0.1)], [(1, [1], 0.1), (0, [1], 0.1)]]:
        result = assess([[0]], [[[0]]], [0.1], pairs)
        assert result["excluded"]
        assert result["reason"] == "incompatible_contrasts"
        assert result["pair_interval"] is None


def test_replayable_feasible_adjustments_survive_even_with_dependent_columns():
    rng = np.random.default_rng(123)
    for _ in range(20):
        x = rng.normal(size=(3, 5, 4))
        x[:, :, 3] = x[:, :, 2]
        b, p, v = rng.normal(size=(3, 5)), rng.normal(size=4), rng.normal(size=(2, 4))
        caps = np.mean((b + x @ p) ** 2, axis=1)
        result = assess(b, x, caps, [(1 - row @ p, row, 0.0) for row in v])
        json.dumps(result, allow_nan=False)
        assert result["status"] == "open"
        lo, hi = result["interval"]
        assert lo <= p[0] <= hi


@pytest.mark.parametrize(
    "b,x,caps,pairs",
    [
        ([[1]], [[[np.nan]]], [0.0], []),
        ([[1]], [[[1]]], [np.inf], []),
        ([[1]], [[[1]]], [-0.1], []),
        ([[1]], [[[1]]], [1], [(1, [0], -1)]),
        ([[1]], [[[1]]], [1], [(1, [0, 1], 0)]),
        ([[1]], [[[1], [2]]], [1], []),
        ([[1]], [[[1]]], [1], [(1, [np.inf], 0)]),
        ([], [], [], []),
    ],
)
def test_malformed_design_abstains(b, x, caps, pairs):
    result = assess(b, x, caps, pairs)
    assert result["status"] == "abstain"
    assert not result["excluded"]
    json.dumps(result, allow_nan=False)
