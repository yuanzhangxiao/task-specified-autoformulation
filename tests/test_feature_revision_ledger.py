"""A duplicated presentation or small fold does not get an extra vote."""

import pytest

from scripts.feature_revision import ledger


def _one(group, values, labels):
    return {
        "group": group,
        "events": labels,
        "arms": {
            k: {"counts": {"nmse": values, "events": len(labels)}}
            for k in ledger.ARMS
        },
    }


def test_means_group_equal_roles_after_reuniting_unequal_folds():
    rows = {
        ("a", "r"): _one("x", 1, ["u"]),
        ("b", "r"): _one("x", 5, ["v", "w", "t"]),
        ("a", "s"): _one("x", 4, ["u"]),
        ("a", "z"): _one("y", 10, ["f"]),
    }
    first, second = ledger.collapse(rows)
    assert first["r"]["refit"] == 4
    assert ledger.paired(first, "ordinary")["mean"] == 6
    assert ledger.paired(second, "ordinary")["mean"] == 7
    rows["a", "r"]["events"] = ["t"]
    with pytest.raises(ValueError, match="Duplicated"):
        ledger.collapse(rows)
    rows["a", "r"]["group"] = "wrong"
    with pytest.raises(ValueError, match="Different numerical panel"):
        ledger.collapse(rows)


def test_failed_trajectory_cannot_disappear_from_mean():
    with pytest.raises(ValueError, match="coverage"):
        ledger._gains({"attempts": 3, "failed": [1]})
