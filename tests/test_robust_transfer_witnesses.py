"""Verify training-only examples and fail closed on broken equality claims."""

import numpy as np
import pytest

from scripts.joint_fitting import recovery
from scripts.robust_transfer import models, preflight, witnesses
from tests.test_robust_transfer_models import observed, one


def example(t):
    raw = observed()
    field = models.build(t.brief, raw, None)
    result = recovery.assess(t.brief, t.data, field, np.array([0.1, 0.1]))
    return {"model": raw, "addition": None, "result": result}


def test_pair_has_distinct_driver_shared_prediction_and_sealed_loss():
    t = one().data
    p = example(t)
    (r,) = witnesses.extract(t, p, p)
    assert r["source_name"] == "load" and r["accessible"] == ["u1"]
    assert r["driver"][0] != r["driver"][1]
    assert r["common_gap_sd"] == 0
    assert r["after"][0] == r["common"] == r["after"][1]
    assert 0 < r["conditional_bound"] <= r["bound"] <= r["loss"]
    assert r["truth"][0][r["sample"]] < r["truth"][1][r["sample"]]
    p["result"]["loss"] += 0.2
    with pytest.raises(ValueError, match="Different training loss"):
        witnesses.extract(t, p, None)


def test_reject_false_gap_or_replay_and_untrusted_text():
    t = one().data
    p = example(t)
    (item,) = preflight.history(t, p["model"])["conditional"]
    y = witnesses.replay(t, p)
    with pytest.raises(ValueError, match="Different observed"):
        witnesses.trace(t, item | {"largest": item["largest"] | {"high": 99}}, y, None)
    y[item["largest"]["low_index"], 0, 1] += 1
    with pytest.raises(ValueError, match="Numerical replay"):
        witnesses.trace(t, item, y, None)
    with pytest.raises(ValueError, match="No single"):
        witnesses.render([{"panel": "empty", "rows": []}])
    value = {"panel": "</script><script>danger", "rows": [{}]}
    assert "<script>danger" not in witnesses.render([value])
    with pytest.raises(ValueError, match="distinct"):
        witnesses.render([value, value])
