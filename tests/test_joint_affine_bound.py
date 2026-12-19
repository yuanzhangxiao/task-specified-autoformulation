"""An observed upstream signal can move when all parameters are refitted."""

import numpy as np
import pytest

from scripts.joint_affine_bound import loss_bound, rank_cost


def example():
    spec = {
        "graph": {
            "variable_types": {"a": "differential", "b": "algebraic"},
            "sources": {"a": ["u"], "b": ["a", "u"]},
            "initializers": {"a": {"mode": "observed_initial", "channel": "a"}},
        },
        "formula": {
            "equations": {"a": "u", "b": "c + k*a - u"},
            "initializers": {},
            "parameters": {"c": 1.0, "k": 2.0},
        },
    }
    t = np.arange(8.0)
    x = t * t
    row = {
        "trajectory_id": "train_a",
        "time": t.tolist(),
        "targets": {"a": x.tolist(), "b": (1.0 + 2 * x - t).tolist()},
        "inputs": {"u": t.tolist()},
        "auxiliaries": {},
        "covariates": {},
    }
    return spec, row, {"a": 1.0, "b": 1.0}


def test_exact_relation_and_moving_predictor():
    spec, r, scales = example()
    assert loss_bound(spec, [r], scales) < 1e-18
    r["targets"]["a"][3] += 1
    # The original clean predictions still cost only one squared error.
    assert 0 < loss_bound(spec, [r], scales) <= 1 / 14
    assert 0 < loss_bound(spec, [r], scales, sd=1, length=0) <= 1
    r["trajectory_id"] = "test_x"
    with pytest.raises(ValueError, match="train"):
        loss_bound(spec, [r], scales)


def test_rank_loss_and_unsupported_relation():
    assert rank_cost(np.ones((4, 2))) == 0
    assert rank_cost(np.eye(2, 3)) == 0
    assert rank_cost(np.eye(2)) == pytest.approx(0.5)
    spec, r, scales = example()
    r["targets"]["a"][3] += 1
    spec["formula"]["equations"]["b"] = "c+k*a*u"
    assert loss_bound(spec, [r], scales) == 0
    spec["formula"]["equations"]["b"] = "c+k*a-u"
    assert loss_bound(spec, [r], {"b": 1.0}) == 0
