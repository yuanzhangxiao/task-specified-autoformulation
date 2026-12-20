"""An ablation can never win selection, including after an interruption."""

import pytest

from scripts.graph_speed import train
from tests.test_graph_speed_fit import sample


def test_only_profile_can_win():
    evidence = {"choices": {"profile": 2, "raw": 0}}
    assert train.schedule(evidence) == {"refit": None, "edit-2": 2, "edit-0": 0}

    def ticket(score, ok=True):
        return {
            "failed": False,
            "scores": {"nmse": score},
            "decision": {"accepted": ok},
        }

    branches = {
        "parent": ticket(0.5),
        "refit": ticket(0.4),
        "edit-0": ticket(0.05),
        "edit-2": ticket(0.2),
    }
    result = train.decide(branches, evidence)
    assert result["selected"] == "edit-2"
    assert result["raw"] == "edit-0"
    branches["edit-2"] = ticket(0.4)
    assert train.decide(branches, evidence)["selected"] == "refit"
    branches["refit"] = ticket(0.36, False)
    branches["edit-2"] = {"failed": True}
    assert train.decide(branches, evidence)["selected"] == "parent"
    evidence["choices"]["profile"] = None
    assert "edit-2" not in train.schedule(evidence)


def test_training_checkpoint(tmp_path, monkeypatch):
    g, rows, sd, _ = sample("cycle")
    optimize = train.fit.optimize
    monkeypatch.setattr(train.fit, "optimize", lambda *a: optimize(*a, budget=[(1, 4)]))
    args = (tmp_path, g, rows, sd, {}, None)
    d = train.revise(*args, "test")
    assert d["training_only"] and d["attempts"]["refit"]["iterations"][0]["calls"] <= 4
    monkeypatch.setattr(
        train.fit, "optimize", lambda *a: pytest.fail("unexpected refit")
    )
    assert train.revise(*args, "test") == d
    with pytest.raises(ValueError, match="Checkpoint"):
        train.revise(*args, "changed")
