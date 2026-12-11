"""Replay admission, check data access and resume without constructing new equations."""

from pathlib import Path

import pytest

from scripts import replay_staged_shape_bridge as replay


@pytest.mark.skipif(
    not replay.TRAINING.is_file(), reason="Archived training intake unavailable"
)
def test_staged_replay_never_reads_validation_and_resumes(tmp_path, monkeypatch):
    read = Path.read_text

    def read_only_training(path, *args, **kwargs):
        assert path.name not in {"validation.json", "val.json", "test.json"}
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_only_training)
    monkeypatch.setattr(
        replay.adapter, "fit", lambda *a, **kw: pytest.fail("unexpected fit")
    )
    monkeypatch.setattr(
        replay.adapter, "validate", lambda *a, **kw: pytest.fail("unexpected score")
    )
    result = replay.run(tmp_path)
    assert result["whole_trajectory_fits"] == result["new_provider_calls"] == 0
    assert set(result["by_origin"]) == {"repaired", "pool"}
    assert sum(r["admitted_graphs"] for r in result["by_origin"].values()) == 6
    assert any("U" in r["algebraic_targets"] for r in result["graphs"])
    assert result["by_origin"]["repaired"]["graphs_with_eligible_equations"] > 0
    assert result["by_origin"]["pool"]["graphs_with_eligible_equations"] > 0
    assert (
        sum(
            r["prefit_status_counts"].get("pointwise_conflict", 0)
            for r in result["by_origin"].values()
        )
        > 0
    )
    monkeypatch.setattr(
        replay, "inspect_graph", lambda *a, **kw: pytest.fail("recomputed")
    )
    assert replay.run(tmp_path) == result


def test_graph_gate_stops_construction_and_rejects_heldout_input(monkeypatch):
    row = {
        "case": "toy",
        "dataset": "synthetic",
        "origin": "pool",
        "structure_sha256": "123",
        "graph": {"variable_types": {"y": "differential"}},
    }
    frozen = {
        "provenance": {},
        "evidence": {
            "split": "train",
            "trajectories": [{"trajectory_id": "train_001"}],
            "context": {"targets": ["y"]},
        },
    }
    monkeypatch.setattr(
        replay,
        "_check_graph",
        lambda *args: {
            "status": "invalid_topology",
            "public_graph_check": "failed",
            "reason": "Missing required path u -> y",
        },
    )
    monkeypatch.setattr(
        replay,
        "build_shape_shortlist",
        lambda *a, **kw: pytest.fail("equations called for missing pathway"),
    )
    result = replay.inspect_graph(row, frozen)
    assert result["formulas"] == []
    assert result["graph_gate"]["public_graph_check"] == "failed"
    frozen["evidence"]["trajectories"][0]["trajectory_id"] = "val_001"
    with pytest.raises(ValueError, match="training events only"):
        replay.inspect_graph(row, frozen)
