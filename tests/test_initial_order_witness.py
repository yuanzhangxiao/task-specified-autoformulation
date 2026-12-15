"""Structural initial-order witnesses and fitted-prediction controls."""

import json

import numpy as np
import pytest

from autoformalism.research.initial_order_witness import assess, fit_ordered
from autoformalism.research.revision_search import MARGIN_SD


def test_product_can_reverse_disposal_for_every_nonnegative_gain():
    # Lower initial action offsets the increase in tissue glucose.
    action = np.array([1.0, 0.85, 0.85])
    tissue = np.array([113.0, 130.0, 130.0])
    plasma = np.array([190.0, 173.0, 173.0])
    b = np.column_stack([np.ones(3), action * tissue, action * plasma])
    ids = ["train_012", "train_013", "train_copy"]
    y = np.array([1.835, 1.916, 1.916])
    c = np.ones(3)
    p = c + b @ np.array([0.5, 0.003, 0.001])
    result = assess(ids, y, c, b, p)
    assert result == assess(ids[::-1], y[::-1], c[::-1], b[::-1], p[::-1])
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["reversed_or_tied"] == result["margin_misses"] == 2
    assert result["pairs"] == result["impossible_pairs"] == 2
    assert result["unique_pairs"] == 1 and result["impossible_orders"] == 2
    (witness,) = result["witnesses"]
    assert witness["higher_ids"] == ["train_013", "train_copy"]
    assert witness["lower_ids"] == ["train_012"]
    assert witness["order_impossible"] and witness["offset_gap"] == 0
    assert witness["basis_gap"] == pytest.approx([0, -2.5, -42.95])
    assert witness["predicted_gap_max"] < 0
    assert witness["required_gap"] == pytest.approx(0.0405)
    # A new unmodulated tissue term invalidates the proof even at zero gain.
    expanded = assess(ids, y, c, np.column_stack([b, tissue]), p)
    assert expanded["reversed_or_tied"] == 2 and not expanded["witnesses"]


def test_offset_can_support_positive_order_but_fail_the_requested_margin():
    args = (["train_a", "train_b"], [1, 3], [3, 3.5], [[1], [1]], [4, 4.5])
    half = assess(*args)
    assert half["impossible_pairs"] == half["margin_misses"] == 1
    assert half["impossible_orders"] == half["reversed_or_tied"] == 0
    assert not half["witnesses"][0]["order_impossible"]
    quarter = assess(*args, fraction=0.25)
    assert quarter["margin_misses"] == quarter["impossible_pairs"] == 0


def test_ignore_observation_roundoff_but_keep_tiny_positive_gain_support():
    up = np.nextafter(1.0, 2.0)
    result = assess(
        ["train_a", "train_b", "train_c"],
        [1.0, up, 2.0],
        [1, 1, 1],
        [[1.0], [up], [up]],
        [1, 1, 1],
    )
    assert result["pairs"] == result["reversed_or_tied"] == 2
    assert result["impossible_orders"] == 1
    assert result["witnesses"][0]["lower_ids"] == ["train_b"]


def test_single_event_and_no_adjustable_gains():
    assert assess(["train_a"], [1], [0], [[]], [0])["pairs"] == 0
    assert (
        assess(["train_a", "train_b"], [1, 2], [0, 0], [[], []], [0, 0])[
            "impossible_orders"
        ]
        == 1
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"ids": []},
        {"ids": ["train_a", "train_a"]},
        {"ids": ["train_a", "validation_b"]},
        {"observed": [0, np.nan]},
        {"offset": [np.inf, 0]},
        {"basis": [[1]]},
        {"basis": [1, 2]},
        {"basis": [[0], [np.inf]]},
        {"predicted": [1]},
        {"fraction": 0},
        {"fraction": True},
        {"fraction": 1.5},
        {"fraction": np.nan},
    ],
)
def test_reject_invalid_inputs(changes):
    args = {
        "ids": ["train_a", "train_b"],
        "observed": [1, 2],
        "offset": [0, 0],
        "basis": [[1], [2]],
        "predicted": [1, 2],
    }
    with pytest.raises(ValueError):
        assess(**(args | changes))


def test_ordered_fit_uses_strongest_initial_gap_and_all_post_initial_errors():
    # U(0) offsets explain 0.5 of the required gap of 2 between the last levels.
    y = np.array([[100, 0.1], [102, 0.1], [102, 0.1], [106, 0.1]])
    design = np.array([[0.5], [1], [1.5], [1], [1.5], [1], [2.5], [1]])
    offset = np.r_[np.zeros(6), 0.5, 0]
    x = fit_ordered(design, y, offset, 2, np.ones(4))
    assert x == pytest.approx([1.5], abs=1e-7)
    report = assess(
        [f"train_{i}" for i in range(4)],
        y[:, 0],
        offset[::2],
        design[::2],
        (offset + design @ x)[::2],
    )
    assert report["pairs"] == 5 and report["margin_misses"] == 0
    with pytest.raises(ArithmeticError):
        fit_ordered(design, y, offset, 2, np.full(4, 0.1))


def test_no_orders_keeps_removal_floor_and_factual_offset_floor():
    y = np.array([[4, 1], [4, 1]])
    # Removals have a zero-based floor. Their offset of -2 forces a gain > 2.
    x = fit_ordered(np.ones((5, 1)), y, [1, 1, 1, 1, -2], 2, [2, 2])
    assert x == pytest.approx([2 + 2 * MARGIN_SD])
    x = fit_ordered(np.ones((4, 1)), y, np.ones(4), 2, [2, 2])
    assert x == pytest.approx([2 * MARGIN_SD])


def test_fitted_caps_exclude_t0_and_removals_but_constrain_each_event():
    y = np.array([[25, 1], [25, 3]])
    x = fit_ordered(np.ones((5, 1)), y, np.zeros(5), 1, [0.25, 4])
    assert x == pytest.approx([1.5])


def test_identical_design_needs_sufficient_offset():
    y = np.array([[1, 1], [3, 1]])
    design = np.ones((4, 1))
    with pytest.raises(ArithmeticError, match="identical"):
        fit_ordered(design, y, np.zeros(4), 1, [2, 2])
    assert fit_ordered(design, y, [0, 0, 1, 0], 1, [2, 2]) == pytest.approx([1])


@pytest.mark.parametrize(
    "changes",
    [
        {"sd": 0},
        {"sd": np.nan},
        {"caps": [1, -1]},
        {"caps": [1]},
        {"fraction": 0},
        {"observed": [[1], [2]]},
        {"observed": [[1, 2], [3, np.inf]]},
        {"design": [[1], [1], [1]]},
        {"offset": [0, 1]},
    ],
)
def test_invalid_fitting_inputs(changes):
    args = {
        "design": np.ones((4, 1)),
        "observed": [[1, 2], [3, 4]],
        "offset": np.ones(4),
        "sd": 1.0,
        "caps": np.ones(2),
    }
    with pytest.raises(ValueError):
        fit_ordered(**(args | changes))
