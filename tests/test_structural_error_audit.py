"""Exercise sealed structural diagnostics on a local, synthetic training archive."""

from dataclasses import replace
from shutil import copytree

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_structural_error_audit as audit
from tests import test_memory_intake

campaign = test_memory_intake.campaign


def test_audit_includes_every_proposal_and_reuses_checkpoints(
    campaign, tmp_path, monkeypatch
):
    parent, revisions, root = (
        campaign / "parent",
        campaign / "revision",
        tmp_path / "results",
    )
    summary = audit.run(parent, revisions, root)
    proposals = sealed_read(revisions / "summary.json")["rows"]
    rows = summary["rows"]
    assert summary["training_only"] and len(rows) == 1 + len(proposals)
    assert rows[0]["parent"] is None
    assert [r["id"] for r in rows[1:]] == [r["id"] for r in proposals]
    for row in rows:
        record = sealed_read(root / "records" / f"{row['id']}.json")
        assert content_hash(record["result"]) == row["result_sha256"]
        assert 0 <= row["per_target"]["T"] == row["training_nmse_lower_bound"]
        assert row["training_nmse_lower_bound"] <= row["fitted_nmse"] + 1e-12

    monkeypatch.setattr(
        audit.structural_error, "assess", lambda *_: pytest.fail("Repeated work")
    )
    assert audit.run(parent, revisions, root) == summary
    monkeypatch.setattr(audit, "_code", lambda: "changed")
    with pytest.raises(ValueError, match="frozen artifact differs"):
        audit.run(parent, revisions, root)
    with pytest.raises(ValueError, match="separate"):
        audit.run(parent, revisions, parent / "results")


@pytest.mark.parametrize(
    ("relative", "message"),
    [
        ("parent/summary.json", "training-only"),
        ("parent/cstr-hard-input.json", "training intake"),
        ("revision/fits/cstr-hard-00-filter-00.json", "candidate receipt"),
    ],
)
def test_resealed_inputs_cannot_change_scope_or_identity(
    campaign, tmp_path, relative, message
):
    base = copytree(campaign, tmp_path / "copy")
    path = base / relative
    data = sealed_read(path)
    del data["artifact_sha256"]
    if "training_only" in data:
        data["training_only"] = False
    elif "train" in data:
        data["train"][0]["trajectory_id"] = "foreign_001"
    else:
        data["upstream"] = "wrong"
    path.unlink()
    sealed_write(path, data)
    with pytest.raises(ValueError, match=message):
        audit.run(base / "parent", base / "revision", tmp_path / "results")


def test_archived_comparison_requires_comparable_scores():
    case = audit.Case(
        None,
        {"train": []},
        {},
        "hash",
        0.5,
        {"a": 0.1, "b": 0.9},
        {"a": 1, "b": 2},
        None,
    )
    report = {
        "status": "complete",
        "mean_excluded": True,
        "pointwise_excluded": False,
        "witnesses": {},
        "training_nmse_lower_bound": 0.1,
        "per_target": {"a": 0.2, "b": 0},
        "scales": case.scales,
    }
    with pytest.raises(ValueError, match="Bound exceeds"):
        audit._row("example", case, report)
    with pytest.raises(ValueError, match="Different fitting scales"):
        audit._row("example", case, {**report, "scales": {"a": 1, "b": 3}})
    unfitted = replace(case, nmse=None, per_target={}, scales=None)
    row = audit._row("example", unfitted, report)
    assert row["fitted_minus_bound"] is None and row["training_nmse_lower_bound"] == 0.1


def test_point_checks_use_same_events_and_times():
    values = {"train_0": 1, "train_1": 3}
    train = [
        {"trajectory_id": k, "time": [0, 1, 2], "targets": {"T": [0, v, 0]}}
        for k, v in values.items()
    ]
    forecast = {k: {"T": [0, 2, 99]} for k in values}
    case = audit.Case(None, {"train": train}, {}, "hash", 1, {}, {}, forecast)
    point = {
        "weights": {"train_0": "-1", "train_1": "1"},
        "observed": values,
        "index": 1,
        "time": 1,
        "minimum_max_error": 1,
    }
    report = {"witnesses": {"T": [point]}}
    audit._check_points("example", case, report)
    point["minimum_max_error"] = 2
    with pytest.raises(ValueError, match="archived point"):
        audit._check_points("example", case, report)
    point["weights"] = {"train_1": "1"}
    point["observed"] = {"train_1": 3}
    with pytest.raises(ValueError, match="Invalid witness"):
        audit._check_points("example", case, report)
