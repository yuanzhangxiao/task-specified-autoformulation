"""Partial corrections, event-level recurrence, and grid-independent gains."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.feature_revision import features
from scripts.protected_rehearsal import shapes
from tests.test_protected_rehearsal_nominate import example


def reports():
    x = np.arange(81)
    y = np.interp(x, [0, 12, 25, 50, 80], [1, 8, 3, 10, 2])
    z = np.interp(x, [0, 50, 80], [1, 10, 2])

    def make(profile):
        return {
            "shapes": [
                {
                    "row": i,
                    "output": 0,
                    "tests": shapes.trace(x, y, values, 3.0),
                }
                for i, values in enumerate(profile)
            ]
        }

    return make([z, z, y]), make([y, z, y]), make([y, y, y])


def test_recurrence_uses_distinct_rows_and_one_pattern_gets_one_vote():
    before, one, both = reports()
    group = features.groups(before)[0]
    assert group["kind"] == "high_pattern"
    assert group["misses"] == 2 and group["applicable"] == 3
    assert len(group["focus"]) > 2
    data = features.gains(group, [(before, both), (before, one)])
    assert data["events"] == [0] and data["complete"] == data["focal"] == 1
    assert data["partial"] == data["individual"] > 1
    assert features.summarize(before)["high_pattern"] == [1, 3]
    assert not features.groups(both)
    assert features.groups(one)[0]["misses"] == 1
    assert not features.gains(group, [(before, one), (one, both)])["focal"]
    wrong = deepcopy(one)
    wrong["shapes"][0]["tests"]["high_turn1"]["observed"] = 45.0
    with pytest.raises(ValueError, match="definition"):
        features.gains(group, [(before, wrong)])
    with pytest.raises(ValueError, match="comparison"):
        features.gains(group, [])


def test_partial_fixes_and_incomplete_panels():
    before, _, _ = reports()
    partial = deepcopy(before)
    partial["shapes"][0]["tests"]["high_turn1"]["ok"] = True
    data = features.gains(features.groups(before)[0], [(before, partial)])
    assert data["focal"] == 0 and data["partial"] == 1
    tests = partial["shapes"][0]["tests"]
    tests["unknown"] = {"ok": False}
    with pytest.raises(ValueError, match="Unrecognized"):
        features.groups(partial)
    del tests["unknown"]
    del tests["high_turn1"]
    with pytest.raises(ValueError, match="Incomplete"):
        features.groups(partial)
    partial["shapes"] = [before["shapes"][0]] * 2
    with pytest.raises(ValueError, match="Repeated"):
        features.groups(partial)


def test_promotion_guard_preserves_prior_commitments_and_both_grids():
    *_, base, _ = example()
    report = base["review"]["report"]
    group = {"focus": [], "kind": "end"}
    broken = {"problems": ["support"]}
    ans = features.audit(group, [report], broken, report, None)
    assert ans["violations"] == ["no_replay", "support"] and not ans["gains"]
    ans = features.audit(group, [report], base["review"], report, report)
    assert not ans["violations"] and ans["gains"]["complete"] == 0
    worse = deepcopy(report)
    worse["nmse"] += 0.001
    ans = features.audit(group, [report], base["review"], report, worse)
    assert "check/aggregate_loss" in ans["violations"]
    assert "aggregate_loss" in features.guard(report, worse)
