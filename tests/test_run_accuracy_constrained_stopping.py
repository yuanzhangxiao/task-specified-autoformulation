"""Exercise prospective ODE stopping without peeking at unbought measurements."""

import json

import numpy as np
import pytest

from scripts import run_accuracy_constrained_stopping as runner


def test_first_score_stopping_and_coverage():
    d = json.loads(runner.CONFIG.read_text())
    # Both survive, only simple, only extended, neither.
    data = np.array(
        [
            [0, 1, 1, 0.0001, 0.0004],
            [1, 1, 0, 0.001, np.nan],
            [1, 0, 1, np.nan, 0.1],
            [1, 0, 0, np.nan, np.nan],
        ]
    )
    answers = runner.decide(data, [], d)
    ref, counts = answers["fit_all"]
    assert list(ref) == [0, 0, 1, -1]
    assert list(counts) == [2, 1, 1, 0]
    for choices, spent in answers.values():
        assert np.array_equal(choices >= 0, ref >= 0)
        assert (spent <= counts).all()
    assert list(answers["score_001"][0]) == [1, 0, 1, -1]
    assert list(answers["score_001"][1]) == [1, 1, 1, 0]
    # Empty development strata require a second fit for learned policies.
    assert np.array_equal(answers["gain_075"][0], ref)
    data[0, 3] = 99.0
    changed = runner.decide(data, [], d)
    assert np.array_equal(answers["score_001"][0], changed["score_001"][0])
    assert changed["fit_all"][0][0] == 1


def test_development_uses_reference_selection_rule_and_support():
    d = json.loads(runner.CONFIG.read_text())
    d["minimum_development_tasks_per_cell"] = 2
    rows = np.array(
        [
            [0, 1, 1, 0.001, 0.01, 0.02, 0.03],
            [0, 1, 1, 0.02, 0.01, 0.8, 0.6],
            [0, 1, 0, 0.002, np.nan, 0.5, np.nan],
        ]
    )
    cells = runner.develop(rows, d)
    cell = next(c for c in cells if c["n"] == 2)
    assert cell["mean_gain"] == pytest.approx(0.005)
    answers = runner.decide(rows[:, :5], cells, d)
    assert answers["gain_01"][1].tolist() == [1, 1, 1]
    assert answers["gain_001"][1].tolist() == [2, 2, 1]
    # Future returns can change reported loss but cannot enter this interface.
    assert runner.score(rows[:, 5:], answers["fit_all"][0], 32).tolist() == [
        0.02,
        0.6,
        0.5,
    ]
    with pytest.raises(ValueError, match="violates"):
        runner.score(rows[:, 5:], np.array([0, 1, 0]), 0.1)


def test_resume_verification_and_fallback(tmp_path):
    d = json.loads(runner.CONFIG.read_text())
    d.update(counts={"development": 32, "calibration": 16, "audit": 8}, batch_size=16)
    summary = runner.run(tmp_path, d)
    assert runner.run(tmp_path, d) == summary
    assert all(s["selected"] == "fit_all" for s in summary["gate"]["selections"])
    assert (
        summary["offline_qualified_fits"]["audit"]
        == summary["audit"]["fit_all"]["fits"]
    )
    path = tmp_path / "audit/batch-000000.npy"
    path.write_bytes(b"altered")
    with pytest.raises(ValueError, match="Different synthetic batch"):
        runner.run(tmp_path, d)
    d["split_seeds"]["audit"] = d["split_seeds"]["development"]
    with pytest.raises(ValueError, match="overlap"):
        runner.run(tmp_path, d)
