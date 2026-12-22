"""Exercise the complete revision schedule without any real benchmark inputs."""

import json

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.coupled_revision import effort, numeric
from scripts.protected_rehearsal import run
from tests.test_protected_rehearsal_nominate import example


def test_full_selection_resumes_and_exposes_provenance(tmp_path, monkeypatch):
    s, _, proof, b, _ = example()
    retained = run.select(s, proof, tmp_path, "plan")
    assert retained["status"] == "unchanged"
    s.expected = np.split(numeric.replay(s.team, b["model"], 8).y, len(s.rows))
    first = run.select(s, proof, tmp_path, "plan")
    assert first["status"] == "assessed"
    assert first["recovery"]["outcome"] == "graph_repaired"
    assert first["stages"]["final"]["route"]["kind"] == "direct"
    assert (
        first["original_graph"]["paths"]
        == first["final_graph"]["paths"]
        == "represented"
    )
    assert not first["final_graph"]["possible_exclusions"]
    assert sum(a["calls"] for a in first["effort"].values()) <= 720

    def fail(*args, **kwargs):
        raise RuntimeError("Solver started twice")

    monkeypatch.setattr(effort, "_attempt", fail)
    monkeypatch.setattr(run.orion_response_fit, "solve", fail)
    assert first == run.select(s, proof, tmp_path, "plan")
    row = sealed_write(
        tmp_path / "decision.json", {"key": "plan", "receipts": run.receipts(tmp_path)}
    )
    assert row == run.check_folder(tmp_path, "plan", row["artifact_sha256"])
    with pytest.raises(ValueError, match="Swapped"):
        run.check_folder(tmp_path, "other")
    with pytest.raises(ValueError, match="Swapped"):
        run.check_folder(tmp_path, "plan", "unknown")
    with pytest.raises(ValueError, match="Checkpoint"):
        run.select(s, proof, tmp_path, "other")
    checkpoint = tmp_path / "starting-model.json"
    checkpoint.write_text(json.dumps({"value": {}}))
    with pytest.raises(ValueError, match="digest"):
        run.check_folder(tmp_path, "plan")


def test_invalid_solver_accounting_and_empty_roster(tmp_path):
    a = {"tag": "expand0", "calls": 15, "audits": []}
    for jobs in (
        [a, a],
        [a | {"tag": "extra"}],
        [a | {"calls": 37}],
        [a | {"calls": -1}],
        [a | {"audits": [0] * 4}],
        [a | {"tag": f"route{j}"} for j in range(5)],
    ):
        with pytest.raises(ValueError):
            run.budget(jobs)
    with pytest.raises(ValueError):
        run.construct(tmp_path / "work", tmp_path, 1)
