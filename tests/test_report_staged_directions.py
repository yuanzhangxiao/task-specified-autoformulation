"""Reproduce plotted training scores and label selected intervention schedules."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_staged_directions import INSULIN, MEAL, render, schedules


def _inputs():
    return {
        f"train_{k:03}": {
            MEAL: [0.0, float(meal), 0.0],
            INSULIN: [0.0, float(insulin), 0.0],
        }
        for k, (meal, insulin) in enumerate(
            ((0, 0), (30, 0), (90, 0), (150, 0), (90, 1))
        )
    }


def _source(root, score=0):
    inputs = _inputs()
    model = "eq-demo"
    records = []
    for key in inputs:
        data = {n: [2.0, 3.0, 2.0] for n in ("Gp", "I", "U")}
        records.append(
            {
                "time": [0.0, 1.0, 2.0],
                "trajectory_id": key,
                "observed": data,
                "predicted": data,
            }
        )
    plan = sealed_write(root / "plan.json", {})
    curves = sealed_write(
        root / "curves.json",
        {
            "plan": plan["artifact_sha256"],
            "inputs": inputs,
            "curves": {model: records},
            "models": {
                model: {
                    "equations": {"I": "b"},
                    "initializers": {},
                    "parameters": {"b": 0.0},
                }
            },
            "meal_effects": {
                model: {
                    "train_002": {
                        "dose_g": 90.0,
                        "status": "scored",
                        "terminal_delta": 0.125,
                        "peak_abs_delta": 0.5,
                    }
                }
            },
        },
    )
    row = {
        "id": model,
        "cohort": "staged-shape-bridge",
        "rank": 0,
        "origin": "repaired",
        "panel": "graph-03",
        "seed": 100,
        "directions": {
            "findings": [
                {
                    "id": "effect",
                    "status": "pass",
                    "witness": {"derivative_order": 2, "gain": 0.1},
                }
            ]
        },
        "target_types": {"I": "differential"},
        "training_nmse": score,
        "per_target_nmse": dict.fromkeys(("Gp", "I", "U"), score),
    }
    cohort = {
        "graphs": 1,
        "slots": 1,
        "prefit_statuses": {"eligible": 1},
        "fitted": 1,
        "structurally_eligible": 1,
        "both_signed_and_structural": 1,
        "also_within_training_nmse_reference": 1,
        "best_fit": {"id": model, "training_nmse": score},
        "best_eligible_and_signed": {"id": model, "training_nmse": score},
    }
    sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "curves_sha256": curves["artifact_sha256"],
            "validation_opened": False,
            "test_opened": False,
            "rows": [row],
            "displayed": [model],
            "summaries": {"example": cohort},
            "training_nmse_reference": 0.1,
        },
    )


def test_doses_choose_median_largest_and_combined_in_id_order():
    inputs = _inputs()
    events = {k: {"time": [0.0, 1.0, 2.0]} for k in inputs}
    assert [k for k, _ in schedules(events, inputs)] == [
        "train_000",
        "train_002",
        "train_003",
        "train_004",
    ]
    bad = inputs | {"val_000": inputs["train_001"]}
    with pytest.raises(ValueError, match="training"):
        schedules(events | {"val_000": events["train_001"]}, bad)


def test_report_replays_curves_and_records_paired_effect(tmp_path):
    _source(tmp_path)
    result = render(tmp_path).read_text()
    assert "+0.1250" in result and "data:image/png;base64" in result
    assert "December rank 0" in result and "dI/dt" in result and "0.1" in result
    assert (tmp_path / "training-trajectories.png").exists()


def test_report_detects_mislinked_score(tmp_path):
    _source(tmp_path, score=0.04)
    with pytest.raises(ValueError, match="NMSE differs"):
        render(tmp_path)
