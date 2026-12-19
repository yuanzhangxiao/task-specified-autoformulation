"""Cross-check exact projection against orthogonal and rank-deficient designs."""

from fractions import Fraction

import numpy as np
import pytest

from scripts.graph_release import language, precision
from tests.test_graph_release_construct import PROMPT, records


def test_distances_include_rank_deficient_and_zero_channels():
    a = np.array([0.0, 1.0, 2.0, 3.0])
    b = np.array([1.0, -1.0, -1.0, 1.0])
    x = np.column_stack([a, 2 * a + 8, np.zeros(4), 2 + b, np.ones(4)])
    assert precision.distances(x) == (0, 0, 0, Fraction(1, 5), 0)
    q = x[:, [3, 1, 4, 2, 0]]
    assert precision.distances(q) == (Fraction(1, 5), 0, 0, 0, 0)
    assert precision.distances(np.ones((1, 3))) == (0, 0, 0)
    with pytest.raises(ValueError):
        precision.distances(np.array([[np.inf]]))


def test_precision_is_scale_invariant_including_subnormals():
    a = np.array([[1.0, 0.0], [2.0, -1.0], [2.0, 0.0], [1.0, -4.0]])
    ref = precision.distances(a)
    assert precision.distances(a * np.array([2.0**-1074, 2.0**1021])) == ref
    assert all(q > 0 for q in ref)


def test_withhold_without_silently_changing_the_fitted_statement():
    train = records()
    c = language.interpret(
        PROMPT + " u cannot affect y. Gaussian SD for y=0.01.", train
    )
    rows = [
        {
            "inputs": {
                "u": r["inputs"]["u"],
                "v": (0.1 * (2 * np.array(r["inputs"]["u"]) + 1)).tolist(),
            },
            "initial": {"y": 2.0},
            "covariates": {},
            "auxiliaries": {},
        }
        for r in train
    ]
    design = precision.monitor(rows)
    assert {item["sensitivity"] for item in design["signals"].values()} == {"rounding"}
    names = ["joint", "y/forbidden_u"]
    records0 = {
        k: {"report_probability": 0.0, "roster_design_risk": {"value": 0}}
        for k in names
    }
    report = precision.filter_report(c, records0, design, "gaussian")
    for k in names:
        assert (
            records0[k]["report_probability"] == 0.0
            and report[k]["report_probability"] is None
        )
        assert report[k]["status"] == "rounding_sensitive_design"
        assert report[k]["robust_point"] == 0.5
        assert "roster_design_risk" not in report[k]
    other = precision.filter_report(c, records0, design, "paired")
    assert other["joint"]["robust_point"] is None
    assert precision.ranges(design, rows[0]) == {
        "outside_initial_range": [],
        "outside_signal_range": [],
    }
    assert precision.ranges(
        design, rows[0] | {"initial": {"y": 10.0}, "inputs": {"u": 3.0, "v": -3.0}}
    ) == {"outside_initial_range": ["y"], "outside_signal_range": ["u", "v"]}
    with pytest.raises(ValueError):
        precision.monitor(train)


def test_roles_independent_and_no_repair_from_prediction_data():
    row = {
        "inputs": {"u": [1.0, 2.0, 3.0]},
        "initial": {"y": 2.0},
        "auxiliaries": {"a": [2.0, 4.0, 6.0]},
        "covariates": {"b": 2.0},
    }
    info = precision.monitor([row])
    assert info["signals"]["u"]["sensitivity"] == "unflagged"
    assert info["signals"]["b"]["sensitivity"] == "exact"
    with pytest.raises(ValueError):
        precision.ranges(info, row | {"targets": {}})
