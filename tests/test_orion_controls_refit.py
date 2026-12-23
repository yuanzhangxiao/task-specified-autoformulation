"""The control must never grow a new path, even with a missing response."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.coupled_revision import effort, numeric
from scripts.graph_release import locks
from scripts.orion_controls import refit
from scripts.protected_rehearsal import nominate, predict, response
from tests.test_protected_rehearsal_nominate import example


def test_unchanged_graph_and_sealed_restart(tmp_path, monkeypatch):
    study, _, proof, parent, _ = example("lag")
    study.expected = np.split(
        numeric.replay(study.team, parent["model"], 8).y, len(study.rows)
    )
    requests = [inputs(row) for row in study.rows]

    def reconstruct(record, events):
        assert record == study.record and events == requests
        return study.team

    def forbidden(*args, **kwargs):
        raise AssertionError("No structural edits or duplicate refitting")

    monkeypatch.setattr(predict.system.System, "load", reconstruct)
    monkeypatch.setattr(nominate, "shortlist", forbidden)
    monkeypatch.setattr(response, "recover", forbidden)
    result = refit.select(study, proof, tmp_path, "synthetic")
    slots = result["slots"]
    assert 18 <= len(slots) <= 20
    assert all(q["calls"] <= 36 and len(q["audits"]) <= 3 for q in slots)
    assert not result["rule"]["route"] and not result["rule"]["model"]["terms"]
    assert result["details"]["cost"] == [0, 0, 0, 0]
    monkeypatch.setattr(effort, "_attempt", forbidden)
    assert locks.plain(result) == locks.plain(
        refit.select(study, proof, tmp_path, "synthetic")
    )
    with pytest.raises(ValueError, match="plan differs"):
        refit.select(study, proof, tmp_path, "changed")
