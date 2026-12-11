"""The directional audit uses all original training receipts and no held-out files."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import matched_direction_intake as intake


def archive(root, monkeypatch):
    formula = {"equations": {"y": "a*x"}, "parameters": {"a": 0.0}}
    graph = {"sources": {"y": ["x"]}}
    slots = [
        {
            "fit_key": str(i),
            "formula": formula,
            "graph_index": 0,
            "rank": i,
            "seed": 50 + i,
            "prefit": {"status": status},
        }
        for i, status in enumerate(["eligible", "pointwise_conflict"])
    ]
    events = [{"trajectory_id": "train_000"}]
    data = sealed_write(root / "train.json", {"train": {intake.DATASET: events}})
    budget = {"starts": 2, "max_evaluations": 10, "wall_seconds": 15}
    plan = sealed_write(
        root / "plan.json",
        {
            "slots": slots,
            "fit_budget": budget,
            "cohort": {
                "training_trajectory_sha256": {intake.DATASET: content_hash(events)},
                "cases": {
                    "case0": {"mechanism_bindings": [], "evidence": {"split": "train"}}
                },
                "rows": [
                    {
                        "case": "case0",
                        "dataset": intake.DATASET,
                        "graph": graph,
                        "arm": "algorithm",
                        "graph_id": "graph0",
                    }
                ],
            },
        },
    )
    receipt_ids = {}
    for slot in slots:
        result = {
            "status": "fitted",
            "parameters": {"a": 1.0},
            "formula_sha256": content_hash(formula),
            "graph_sha256": content_hash(graph),
            "budget": budget | {"seed": slot["seed"]},
            "evaluations": 10,
            "starts_attempted": 2,
            "scales": {"y": 1.0},
            "negative_samples": {"y": 0},
            "maximum_scaled_grid_difference": 0.0,
            "training_nmse": 0.03,
        }
        key = slot["fit_key"]
        fit = sealed_write(
            root / "fits" / f"{key}.json",
            {
                "plan": plan["artifact_sha256"],
                "slot_sha256": content_hash(slot),
                "formula": formula,
                "fit_key": key,
                "result": result,
            },
        )
        receipt_ids[key] = fit["artifact_sha256"]
    freeze = sealed_write(
        root / "eligibility-freeze.json",
        {
            "plan": plan["artifact_sha256"],
            "fit_receipts": receipt_ids,
        },
    )
    monkeypatch.setattr(intake.matched, "LEGACY_PLAN", plan["artifact_sha256"])
    monkeypatch.setattr(intake.adapter, "TRAIN", data["artifact_sha256"])
    monkeypatch.setattr(intake, "TRAINING_FREEZE", freeze["artifact_sha256"])


def test_records_fit_separately_from_admission_and_never_reads_held_out(
    tmp_path, monkeypatch
):
    archive(tmp_path, monkeypatch)
    out = intake.load_matched(tmp_path, tmp_path / "train.json")
    assert len(out["rows"]) == 2
    assert [r["historical_eligible"] for r in out["rows"]] == [True, False]
    assert all(r["fit"]["parameters"] == {"a": 1.0} for r in out["rows"])
    assert out["training"] == out["cases"]["case0"]["evidence"]["trajectories"]


def test_changed_vector_is_rejected_even_in_a_self_consistent_receipt(
    tmp_path, monkeypatch
):
    archive(tmp_path, monkeypatch)
    f = tmp_path / "fits" / "0.json"
    record = sealed_read(f)
    record.pop("artifact_sha256")
    record["result"]["parameters"]["a"] *= -1
    f.unlink()
    sealed_write(f, record)
    with pytest.raises(ValueError, match="frozen training endpoint"):
        intake.load_matched(tmp_path, tmp_path / "train.json")


@pytest.mark.parametrize(
    "field", ["parameters", "budget", "graph_sha256", "formula_sha256"]
)
def test_vector_requires_fit_formula_graph_and_budget(tmp_path, monkeypatch, field):
    archive(tmp_path, monkeypatch)
    original = sealed_read(tmp_path / "fits" / "0.json")
    graph = sealed_read(tmp_path / "plan.json")["cohort"]["rows"][0]["graph"]
    result = deepcopy(original["result"])
    result[field] = {"q": 2.0} if field == "parameters" else "changed"
    with pytest.raises(ValueError):
        intake._verify_fit(
            result, original["formula"], graph, original["result"]["budget"]
        )


@pytest.mark.skipif(
    not (intake.DEFAULT / "plan.json").is_file() or not intake.TRAINING.is_file(),
    reason="November local research archive is optional",
)
def test_archived_training_roster_is_complete():
    out = intake.load_matched()
    rows = out["rows"]
    assert len(rows) == 96
    assert len({r["graph_id"] for r in rows}) == 48
    assert len(out["training"]) == 16
    assert sum(r["fit"] is not None for r in rows) == 96
    assert sum(r["historical_eligible"] for r in rows) == 82
