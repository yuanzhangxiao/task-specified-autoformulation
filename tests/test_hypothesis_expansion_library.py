"""Separate the training choices from later observation availability."""

import pytest

from scripts.hypothesis_expansion import library_trial as trial


def test_new_model_quarantine():
    ref = {
        "metrics": {
            k: {"warnings": [], "nmse": 0.5 if k == "single" else 1.0}
            for k in trial.signatures.OPERATORS
        },
        "selected": {"original": "single"},
    }
    warning = {
        "fitted": {"curves": None, "warnings": ["fit failure"], "params": None},
        "optimum": None,
    }
    task = {"binding": {}}
    rows = [{"slots": ["broken", "single"]}]
    result = trial.summarize_fit(task, [], {"broken": warning}, ref, rows, False)
    assert result["params"] == {}
    assert result["calls"] == {"broken": 0}
    choice = result["choices"][0]
    assert choice["first"] is None and choice["either"] == "single"
    assert choice["base"] == choice["plus_two"] == "single"
    mismatch = warning | {"optimum": {"params": [1.0, 0.5], "fit_nmse": 0.01}}
    with pytest.raises(ValueError, match="parameters"):
        trial.summarize_fit(task, [], {"broken": mismatch}, ref, rows, False)


def test_issuance_requires_each_committed_coefficient(tmp_path):
    setup = {"calibration": {}}
    args = (tmp_path, tmp_path, "graph", {}, {}, setup, {}, {"index": "same"})
    assert not trial.attempt(*args, ([], {}))
    with pytest.raises(ValueError, match="roster"):
        trial.attempt(*args, ([], {"another": [1, 1]}))
    with pytest.raises(ValueError, match="roster"):
        trial.attempt(*args[:-2], {"new": {"loss": "v**3"}}, args[-1], ([], {}))
