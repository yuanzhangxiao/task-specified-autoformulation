"""The historical release can be consulted only after fitting."""

import pytest

from scripts.efficient_assessment.replication import verify


def test_retains_absent_matches_and_rejects_changed_fit():
    old = {
        "arms": {"a": {"parent": "h00_0", "against": {"k": {"rival": None}}}},
        "trials": 2,
        "selected": {"h00_0": {"error": 1.0}},
    }
    x = {"config": {"method": "same"}, "tasks": {"opaque": {"folds": [old, old]}}}
    selection = {
        "choices": {"a/parent": "h00_0", "a/opponent/k": None},
        "fits": {"h00_0": {"error": 1.0}},
    }
    y = {
        "config": x["config"],
        "tasks": {
            "opaque": [
                {
                    "arms": {"full": {"settings": 2}},
                    "index": [0, i],
                    "finalists": selection,
                }
                for i in range(2)
            ]
        },
    }
    assert verify(x, y) == {"tasks": 1, "settings": 4, "queries": 4, "covered": 2}
    selection["fits"]["h00_0"]["error"] = 0.75
    with pytest.raises(ValueError, match="numerical"):
        verify(x, y)
    selection["choices"]["a/parent"] = None
    with pytest.raises(ValueError, match="choice"):
        verify(x, y)
