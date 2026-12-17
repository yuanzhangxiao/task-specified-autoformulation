"""Training isolation, opportunity bounds and locked threshold review."""

from copy import deepcopy

import pytest

from scripts import audit_joint_coverage as audit
from scripts import run_joint_rehearsal as study
from scripts import score_joint_rehearsal as score
from tests.test_candidate_fitting import _case
from tests.test_integrated_training import _panel_run


def test_one_required_schedule_needs_its_control_in_the_same_complement():
    contract, _, rows = _case()
    rows[1]["inputs"]["d"][1] += 1
    result = audit.opportunities(contract, rows)
    assert not result["blockers"]
    (pair,) = result["inputs"]["u"]["schedule_pairs"]
    assert (pair["off"], pair["on"]) == ("train_0", "train_2")
    assert audit.opportunities(contract, rows[1:])["blockers"] == {"u": "no_match"}
    assert audit.opportunities(contract, rows[:2])["blockers"] == {"u": "unexcited"}
    for row in rows:
        row["inputs"]["u"] = [7] * 4
    assert audit.opportunities(contract, rows)["blockers"] == {"u": "constant"}
    assert not audit.opportunities(contract | {"required_inputs": []}, rows)["blockers"]
    with pytest.raises(ValueError, match="Unknown required"):
        audit.opportunities(contract | {"required_inputs": ["missing"]}, rows)
    rows[1]["trajectory_id"] = "test_001"
    with pytest.raises(ValueError, match="unique train"):
        audit.opportunities(contract, rows)


def test_only_a_complete_forecast_passing_other_gates_has_a_break_even_limit():
    full = {"interpretation": {"forecast": "selected", "hypothesis": {"model": "h"}}}
    rows = [
        {
            "event": name,
            "status": "forecast",
            "nmse": 0.25,
            "per_target": {"y": 0.25},
            "persistence": {"y": 0.5},
        }
        for name in ["train_a", "train_b"]
    ]

    def review():
        return audit.threshold_review(
            score.conclude(["train_a", "train_b"], rows, full)
        )

    assert review()["minimum_passing_nmse_limit"] == 0.25
    assert review()["minimum_complete_rms_allowance_sd"] == 0.5
    rows[1]["persistence"]["y"] = 0
    assert review()["minimum_passing_nmse_limit"] is None
    rows[1]["status"] = "abstained"
    assert review()["minimum_complete_rms_allowance_sd"] is None
    assert review()["minimum_passing_nmse_limit"] is None


def test_audit_reads_locked_complements_without_refit_or_writes(tmp_path, monkeypatch):
    contract, spec, train = _case()
    rows = [deepcopy(train[0]) | {"trajectory_id": f"train_{i}"} for i in range(8)]
    rows[-1]["inputs"]["u"][1] = 1
    _panel_run(tmp_path, monkeypatch, contract, spec, rows)
    monkeypatch.setattr(
        study.engine.integrated_roster,
        "generate",
        lambda *_: {"candidates": [], "provenance": []},
    )
    root = tmp_path / "synthetic"
    task = "phase_c_control"
    study.run(root, tasks=(task,))
    score.run(root, tasks=(task,))
    files = {p: p.stat().st_mtime_ns for p in root.rglob("*")}

    def forbidden(*_, **__):
        pytest.fail("No construction, fitting or forecast generation in this audit")

    monkeypatch.setattr(study.engine, "_pipeline", forbidden)
    monkeypatch.setattr(score, "_assess", forbidden)
    summary = audit.audit(root)
    case = summary["cases"][task]
    assert summary["blocked_search_calls"] == 0
    assert case["forecast_count_upper_bound"] == 6
    assert case["forecast"]["forecasted"] == 0
    assert {p: p.stat().st_mtime_ns for p in root.rglob("*")} == files
    rows[-1]["inputs"]["u"][1] = 0
    with pytest.raises(ValueError, match="stale"):
        audit.audit(root)
