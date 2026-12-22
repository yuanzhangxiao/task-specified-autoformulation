"""The combined rule starts before the original response outcomes are known."""

from copy import deepcopy

import pytest

from scripts.graph_release import locks
from scripts.protected_rehearsal import joint, run, search
from tests.test_protected_rehearsal_audit import solved


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_joint_uses_only_the_equation_prefix_and_resume(tmp_path, monkeypatch, kind):
    source, folder = tmp_path / "earlier", tmp_path / "now"
    source.mkdir()
    folder.mkdir()
    record, _, _, study, _, _, proof = solved(source, monkeypatch, kind)
    record = locks.plain(record | {"receipts": run.receipts(source)})
    clean = joint.prefix(record)
    assert "recovery" not in clean and "final" not in clean["stages"]
    assert all(s["tag"].startswith(("refit", "expand")) for s in clean["slots"])
    assert all(s.startswith(("refit", "expand")) for s in clean["receipts"])
    different = deepcopy(record)
    different["recovery"] = {"focus": "do not use this"}
    different["stages"]["final"] = None
    different["slots"] = [
        s for s in different["slots"] if s["tag"].startswith(("refit", "expand"))
    ]
    assert joint.prefix(different) == clean
    job = search.Search(study, folder, "isolated", clean["grid"])
    out = joint.apply(job, proof, clean, source)
    assert out["recovery"]["outcome"] == "graph_repaired"
    assert out["rule"]["route"]["kind"] == kind
    assert out["metrics"]["agreement_sd"] < 1e-5
    assert out["effort"]["route"]["attempts"] <= 4
    hashes = run.receipts(folder)
    assert locks.plain(out) == locks.plain(joint.apply(job, proof, clean, source))
    assert run.receipts(folder) == hashes
    changed = deepcopy(clean)
    changed["profiles"]["pool"][0]["nmse"] += 0.1
    with pytest.raises(ValueError, match="shortlist"):
        joint.apply(job, proof, changed, source)


def test_joint_invalid_worker_budget(tmp_path):
    with pytest.raises(ValueError, match="worker"):
        joint.experiment(tmp_path, tmp_path, 0)
