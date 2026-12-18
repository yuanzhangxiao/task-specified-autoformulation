"""Controlled missing curvature, equivalent directions and metric conflicts."""

import numpy as np
import pytest

from autoformalism.research import conditional_edits as ce
from autoformalism.research.equation_sensitivity import Objective


def example():
    x = np.linspace(-1, 1, 41)
    return np.column_stack([-0.001 * x**2, x, x**2])


def test_only_the_missing_curvature_resolves_the_error():
    curve = example()
    trial = ce.incremental([Objective("whole", curve, True)], -np.ones(2), np.ones(2))
    assert trial["status"] == "nominated"
    assert trial["parent"]["reduction"] == pytest.approx(0, abs=1e-14)
    assert trial["increment"] == pytest.approx(trial["loss"])
    assert trial["child"]["step"] == pytest.approx([0, 0.001], abs=1e-10)
    duplicate = curve.copy()
    duplicate[:, 1] = curve[:, 2]
    old = ce.incremental([Objective("whole", duplicate, True)], -np.ones(2), np.ones(2))
    assert old["status"] == "below_threshold"
    scores = [dict(trial, id="curve"), dict(old, id="copy")]
    assert ce.choose(scores)["edit"] == ce.choose(scores[::-1])["edit"] == "curve"


def test_protected_downstream_and_signed_bounds_block_the_edit():
    curve = example()
    goal = Objective("primary", curve, True)
    protected = Objective("downstream", np.array([[1.0, 0.0, 1.0]]))
    for metrics, hi in (([goal, protected], 1), ([goal], 0)):
        score = ce.incremental(metrics, -np.ones(2), np.array([1, hi]))
        assert score["status"] == "below_threshold"
        assert ce.choose([dict(score, id="a")])["edit"] is None


def test_invalid_or_incomplete_never_selects():
    goal = Objective("primary", example(), True)
    with pytest.raises(ValueError):
        ce.incremental([goal, goal], -np.ones(2), np.ones(2))
    with pytest.raises(ValueError):
        ce.incremental([goal], -np.ones(2), np.ones(2), slacks=-np.ones((1, 3)))
    assert ce.choose([{"status": "unresolved", "id": "a"}])["edit"] is None
    assert ce.choose([])["edit"] is None
