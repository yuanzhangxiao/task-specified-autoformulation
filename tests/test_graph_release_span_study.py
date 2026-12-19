"""Verification of paired accounting, costs and restarts."""

from copy import deepcopy

import pytest

from scripts.graph_release import span_study as study


def test_outcomes_separate_from_times_and_paired():
    x = study.one("isolated", 0, 1.0, True)
    y = study.one("isolated", 0, 1.0, False)
    a = study.summarize([[x], [y]])
    assert a["instances"] == 1
    assert a["different_incumbents"] == 0
    assert a["span"]["minimum_cost"] == 1
    z = deepcopy(y)
    z["outcomes"]["span"]["fits"] += 5
    with pytest.raises(ValueError):
        study.summarize([[x], [z]])


def test_resume_preserves_timing_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "GROUPS", {"one": (1, 2, 0.001)})
    monkeypatch.setattr(study.timing, "TRIALS", 1)
    result = study.run(tmp_path)
    assert result == study.run(tmp_path)
    monkeypatch.setattr(study, "GROUPS", {"two": (1, 2, 1.0)})
    with pytest.raises((ValueError, FileExistsError)):
        study.run(tmp_path)
