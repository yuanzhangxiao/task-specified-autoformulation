"""Fail before fitting for changed enrollment or measurements."""

import pytest

from scripts.joint_construction import training


def test_full_only_and_changed_start():
    m = {"new/full": {"fit_indices": list(range(16))}, "new/A": {}}
    assert training.full_entries(m, {"new": "task"}) == ["new/full"]
    m["new/full"]["fit_indices"][0] = 2
    with pytest.raises(ValueError, match="sixteen"):
        training.full_entries(m, {"new": "task"})
    with pytest.raises(ValueError, match="sixteen"):
        training.full_entries(m, {})


def test_workers_checked_before_inputs():
    with pytest.raises(ValueError, match="workers"):
        training.run(None, 0)
