"""The models freeze before requests. Reject mismatched records on evaluation."""

from pathlib import Path

import pytest

from scripts.graph_gains import revision, study
from tests.test_graph_gains_revision import arguments


def test_separate_training_and_issuance(tmp_path, monkeypatch):
    opt, chosen, rows = arguments()
    tag = "packet/fold-0"
    folder = tmp_path / tag
    locked = revision.refine(folder, opt, chosen, rows)
    digest = locked["artifact_sha256"]
    monkeypatch.setattr(study.release, "packet", lambda *args: ("prompt", rows))
    monkeypatch.setattr(study.parents, "complement", lambda *args: ("prompt", rows))
    spec = {"omit": [rows[1]["trajectory_id"]]}
    item = Path("packet"), spec
    _, issued = study.issue(tmp_path, tag, item, digest)
    metrics = study.evaluate(folder, item, digest, issued)
    assert list(metrics["events"]) == spec["omit"]
    assert metrics["integration"] < 1e-4
    with pytest.raises(ValueError, match="Wrong forecast"):
        study.evaluate(folder, item, digest, "altered")
    with pytest.raises(ValueError, match="assignment"):
        study.issue(tmp_path, tag, (item[0], {"omit": ["missing"]}), digest)
    # These values are outcomes. They can change the score but not the issue.
    next(iter(rows[1]["targets"].values()))[-1] += 1
    assert study.issue(tmp_path, tag, item, digest)[1] == issued
    assert study.evaluate(folder, item, digest, issued) != metrics


def test_need_matched_plans(tmp_path):
    with pytest.raises(ValueError, match="both separate"):
        study.plans(tmp_path, tmp_path, None, [])
