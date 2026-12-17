"""Real fitter and forecast replay, with a tiny controlled task and every fold."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import report_joint_rehearsal, review_joint_rehearsal
from scripts import run_joint_rehearsal as runner
from scripts import score_joint_rehearsal as assessment
from tests.test_candidate_fitting import _case
from tests.test_integrated_training import _panel_run


def _forecast(event, loss=0.04):
    return {
        "status": "forecast",
        "event": event,
        "nmse": loss,
        "per_target": {"y": loss},
        "persistence": {"y": 0.5},
    }


def test_approval_requires_both_a_full_fit_and_complete_forecasting():
    rows = [_forecast("train_a"), _forecast("train_b")]
    ids = [r["event"] for r in rows]
    full = {"interpretation": {"forecast": "selected", "hypothesis": {"model": "h"}}}
    d = assessment.conclude(ids, rows, full)
    assert d["outcome"] == "conditional_forecast"
    assert d["minimum_complete_rms_allowance_sd"] == 0.2
    assert d["recommended_model"] == "h"
    refused = assessment.conclude(
        ids, rows, {"interpretation": {"forecast": "abstained"}}
    )
    assert refused["reasons"] == ["no_all_training_export"]
    assert refused["recommended_model"] is None
    with pytest.raises(ValueError, match="exactly once"):
        assessment.conclude(ids, rows[:1], full)
    rows[0]["status"] = "abstained"
    partial = assessment.conclude(ids, rows, full)
    assert partial["outcome"] == "abstain" and not partial["recommended_model"]
    assert partial["minimum_complete_rms_allowance_sd"] is None


def test_masks_omissions_before_constructing_and_verifies_every_seal(
    tmp_path, monkeypatch
):
    task = "phase_c_control"
    c, spec, train = _case()
    rows = [deepcopy(train[i % 3]) | {"trajectory_id": f"train_{i}"} for i in range(12)]
    _panel_run(tmp_path, monkeypatch, c, spec, rows)

    def stub(contract, train, limit):
        assert len(train) in (9, 12)
        return {
            "candidates": [spec],
            "provenance": [
                {"origin": "fixture", "spec_sha256": runner.content_hash(spec)}
            ],
        }

    monkeypatch.setattr(runner.engine.integrated_roster, "generate", stub)
    root = tmp_path / "search"
    frozen = runner.run(root, tasks=(task,))
    assert len(frozen["decisions"]) == 5
    assert runner.run(root, tasks=(task,)) == frozen
    report = assessment.run(root, tasks=(task,))
    assert report == assessment.run(root, tasks=(task,))
    case = report["cases"][task]
    assert case["forecast_review"]["expected"] == 12
    assert case["outcome"] == "conditional_forecast"
    assert case["forecast_review"]["nmse"] < 1e-12

    def inspect(packet, contract, spec, fit, train):
        assert len(train) in (9, 12)
        assert packet.name == task
        return {"status": "unavailable"}

    monkeypatch.setattr(review_joint_rehearsal.independent, "audit", inspect)
    review = review_joint_rehearsal.review(root)
    assert len(review["exports"]) == 5
    assert report == assessment.run(root, tasks=(task,))
    page = report_joint_rehearsal.render(root).read_text()
    assert "0/5 exports" in page and "Failed 0 · Unavailable 5" in page
    assert "12/12" in page and "data:image/png" in page
    assert report["artifact_sha256"] in page
    wrong = deepcopy(case)
    wrong["folds"]["fold-0"]["assessment"] = "stale"
    with pytest.raises(ValueError, match="Inconsistent report"):
        report_joint_rehearsal._read(root, task, wrong, report["evaluation"])
    fold = root / task / "fold-0"
    plan = sealed_read(fold / "plan.json")
    decision = sealed_read(fold / "decision.json")
    split = plan["input"]
    assert not set(split["events"]) & set(split["omitted"])
    with pytest.raises(ValueError, match="Wrong fold"):
        assessment._verify_fold(
            fold, decision["artifact_sha256"], plan["code"], split, []
        )
    # Tamper only with the first held observation. Reusing a decision would leak.
    by_id = {r["trajectory_id"]: r for r in rows}
    by_id[split["omitted"][0]]["targets"]["y"][1] += 2
    with pytest.raises(ValueError, match="Changed forecast"):
        review_joint_rehearsal.review(root)
    with pytest.raises(ValueError, match="stale"):
        assessment.run(root, tasks=(task,))


def test_interpretation_abstention_is_reportable(tmp_path, monkeypatch):
    c, spec, train = _case()
    rows = [deepcopy(train[i % 3]) | {"trajectory_id": f"train_{i}"} for i in range(6)]
    _panel_run(tmp_path, monkeypatch, c, spec, rows)
    monkeypatch.setattr(runner.engine.prose_reader, "incumbent", lambda *_: None)
    root = tmp_path / "absent"
    tasks = ("phase_c_control",)
    runner.run(root, tasks=tasks)
    summary = assessment.run(root, tasks=tasks)
    assert summary["cases"][tasks[0]]["forecast_review"]["forecasted"] == 0
    assert not review_joint_rehearsal.review(root)["exports"]
    html = report_joint_rehearsal.render(root).read_text()
    assert "unsupported interpretation" in html and "0/6" in html
