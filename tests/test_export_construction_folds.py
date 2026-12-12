"""No omitted training outcomes may enter subset-specific registration."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import export_construction_folds as folds
from scripts import run_automatic_construction as run


def test_fitting_only_records_and_abstention(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "TASKS", {"basin": run.TASKS["basin"]})
    monkeypatch.setattr(run, "LIMIT", 1)
    monkeypatch.setattr(
        run, "fit_formula", lambda *args: pytest.fail("fitting was called")
    )
    read = run.events

    def training_only(packet, split):
        assert split == "train"
        return read(packet, split)

    monkeypatch.setattr(run, "events", training_only)
    first = folds.build(tmp_path)
    assert first["optimizer_fits"] == 0
    assert first["panels"]["basin-0"]["nominees"] == 0
    assert first["panels"]["basin-1"]["nominees"] == 1
    for key, entry in first["panels"].items():
        panel = sealed_read(tmp_path / f"{key}.json")
        assert len(panel["fit_ids"]) == 4
        assert set(panel["fit_ids"]).isdisjoint(entry["omitted_ids"])
        assert panel["artifact_sha256"] == entry["sha256"]
    monkeypatch.setattr(folds, "_generate", lambda *args: pytest.fail("repeated"))
    assert folds.build(tmp_path) == first
    monkeypatch.setattr(run, "LIMIT", 2)
    with pytest.raises(ValueError, match="changed"):
        folds.build(tmp_path)


def test_intervention_fold_and_bad_partitions():
    rows = [{"trajectory_id": f"train_{i:03d}"} for i in range(16)]
    assert folds.partition("t2-easy", rows)["C"] == [
        "train_002",
        "train_007",
        "train_013",
        "train_015",
    ]
    with pytest.raises(ValueError, match="disjoint"):
        folds.partition("t2-easy", rows[:-1])
    with pytest.raises(ValueError, match="disjoint"):
        folds.partition("basin", [*rows, {"trajectory_id": "val_000"}])
