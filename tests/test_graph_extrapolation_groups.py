from itertools import product
from math import isclose

import numpy as np
import pytest

from scripts.graph_extrapolation import groups, train


def _row(i, peak, scale=1, shift=0):
    return {
        "trajectory_id": str(i),
        "time": [0.0, 0.5, 1.0],
        "inputs": {"q": [shift, shift + scale * peak, shift]},
    }


def test_similar_sequences_and_aliases():
    rows = [
        _row(i, p) for i, p in enumerate([1.0, 1.0, -1.0, -1.0, 2.0, -2.0, 3.0, -3.0])
    ]
    result = groups.group(rows, 2)
    assert result["size_cost"] == 32
    assert set(map(tuple, result["folds"])) == {
        ("0", "1", "4", "6"),
        ("2", "3", "5", "7"),
    }
    other = [
        _row(i, p, 2, 10)
        for i, p in enumerate([1.0, 1.0, -1.0, -1.0, 2.0, -2.0, 3.0, -3.0])
    ]
    for r in other:
        r["inputs"] = {"a": r["inputs"]["q"]}
        r["time"] = [0.0, 1.0, 2.0]
    assert groups.group(other[::-1], 2) == result
    with pytest.raises(ValueError, match="field"):
        groups.group([rows[0] | {"targets": {}}, *rows[1:]])
    with pytest.raises(ValueError, match="distinct"):
        groups.group(rows[:2])


def test_linear_distance_is_knot_invariant():
    # Two representations of the same ramp and a flat command.
    rows = [_row(i, 0.0) for i in range(3)]
    rows[0].update(time=[0, 2], inputs={"q": [0, 1]})
    rows[1].update(time=[0, 1, 2], inputs={"q": [0, 0.5, 1]})
    knots, ids, signals = groups.commands(rows)
    assert ids == [["0", "1"], ["2"]]
    assert isclose(groups.distances(knots, signals)[0, 1], 1 / 3)


@pytest.mark.parametrize(
    "weights", [[3, 1, 1, 1, 1, 2], [1, 2, 4, 2, 4, 1], [1, 1, 1, 1, 1, 1]]
)
def test_exact_assignment_matches_exhaustive_search(weights):
    x = np.array([0, 0.1, 0.2, 0.6, 0.8, 1.0])
    d = (x[:, None] - x[None, :]) ** 2
    result, tag = groups.partition(weights, d, 3)
    assert tag == "subset_dp"

    def cost(v):
        count = 0
        val = 0.0
        for i in range(3):
            w = np.array(weights) * (np.array(v) == i)
            count += sum(w) ** 2
            val += w @ d @ w / (2 * sum(w))
        return count, val

    target = min(cost(v) for v in product(range(3), repeat=len(x)) if len(set(v)) == 3)
    np.testing.assert_allclose(result[:2], target)


def test_large_input_and_bad_plan(tmp_path):
    out = groups.group([_row(i, i) for i in range(17)])
    assert out["method"] == "greedy_swaps" and out["size_cost"] == 73
    with pytest.raises(ValueError):
        train.plan(tmp_path, [tmp_path], 4)
    with pytest.raises(ValueError):
        train.execute(None, [], 0)
