"""Check aliasing, independent forcing cohorts, and sealed sensor assessment."""

import numpy as np
import pytest

from scripts import check_witness_revision_transfer as trial


def test_alias_generation_and_forcing_separates_scoring_roles():
    x, y = trial.events("aliased", 1, "fit")
    np.testing.assert_array_equal(x[0], x[1])
    x2, y2 = trial.events("aliased", 1, "fit")
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(y, y2)
    separate, _ = trial.events("aliased", 1, "select")
    assert not np.array_equal(x[:, : len(separate[0])], separate)
    with pytest.raises(ValueError, match="Unknown"):
        trial.events("aliased", 1, "invalid")


def test_fit_and_select_do_not_generate_held_events(monkeypatch):
    original = trial.events
    roles = []

    def record(law, seed, role):
        roles.append(role)
        return original(law, seed, role)

    monkeypatch.setattr(trial, "events", record)
    decision = trial.decision("gate_a", 0)
    assert roles == ["fit", "select"]
    assert len(decision["shortlists"]["expanded"]) <= 2
    assert decision["choices"]["expanded"] in decision["models"]
    score = trial.assess(decision)
    assert roles[-1] == "held"
    assert 0 <= score["expanded"]["joint_passes"] <= trial.EVENTS["held"]


def test_linear_null_and_immutability(tmp_path):
    before = trial.run(tmp_path, seeds=1)
    assert before["summary"]["linear"]["arms"]["linear"]["joint_passes"] >= 3
    assert trial.run(tmp_path, seeds=1) == before
    with pytest.raises(ValueError, match="frozen"):
        trial.run(tmp_path, seeds=2)
