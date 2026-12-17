"""Keep earlier decisions immutable while checking for excessive abstentions."""

from copy import deepcopy

import pytest

from autoformalism.research import candidate_fitting, integrated_specification
from scripts import forecast_acceptance as study
from tests.test_candidate_fitting import _case


def test_only_feature_error_can_be_relaxed():
    c, spec, train = _case()
    fit = candidate_fitting.fit_candidate(c, spec, train, calls_per_start=90)
    plan = study.joint_construction.requests(
        c, train, integrated_specification.assess(c, train)
    )
    with pytest.raises(ValueError, match="recurring"):
        study.check(plan, spec, train, fit)
    fit["decision"] = {
        "action": "review_equations",
        "reasons": [study.POLICY["warning"]],
        "persistent": [{"kind": "peak"}],
    }
    before = deepcopy(fit)
    assert not study.check(plan, spec, train, fit)
    assert fit == before
    assert study.check(plan, spec, train, fit | {"numerical_agreement": False})
    for attempt in fit["attempts"]:
        if "report" in attempt:
            attempt["report"]["reasons"] = ["training mean error above limit"]
    assert "training mean error above limit" in study.check(plan, spec, train, fit)


def test_other_failures_are_never_rescued(tmp_path):
    parent = {
        "action": "review_equations",
        "reasons": [study.POLICY["warning"]],
        "admission": ["review_equations"],
        "numerical_agreement": True,
    }
    assert study._eligible(parent)
    for change in (
        {"action": "continue_fit"},
        {"numerical_agreement": False},
        {"admission": ["review_equations", "mechanism"]},
        {"reasons": [study.POLICY["warning"], "additional"]},
    ):
        answer = study.choose(
            tmp_path,
            {
                "status": "abstained",
                "reason": "no_eligible_fit",
                "branches": [{"parent": parent | change, "trials": [parent]}],
            },
            [],
        )
        assert answer["route"] == "abstain" and answer["model"] is None
    answer = study.choose(
        tmp_path, {"status": "abstained", "reason": "unsupported_preparation"}, []
    )
    assert answer["route"] == "abstain"


def test_risk_uses_only_added_events_and_retains_failures():
    from scripts import score_forecast_acceptance as scoring

    record = {
        "event": "train_u",
        "status": "forecast",
        "route": "original",
        "nmse": 0.01,
        "per_target": {"y": 0.01},
        "persistence": {"y": 0.3},
        "misses": [],
        "one_step": 0.001,
        "affine": {"nmse": 0.02, "misses": []},
    }
    extra = record | {
        "event": "train_v",
        "route": "warning",
        "nmse": 0.05,
        "misses": [{"target": "y"}],
        "per_target": {"y": 0.05},
    }
    ids = ["train_u", "train_v"]
    response = scoring.summarize(
        [record, extra], {"model": True, "route": "warning"}, ids
    )
    assert response["forecast_checks_pass"]
    assert response["original_count"] == 1
    assert response["additional"]["mean"] == 0.05
    assert response["all_issued"]["wins"] == 1
    assert response["additional"]["feature_misses"] == 1
    extra["status"] = "failed"
    response = scoring.summarize(
        [record, extra], {"model": True, "route": "warning"}, ids
    )
    assert response["additional"] is None and not response["forecast_checks_pass"]
    with pytest.raises(ValueError, match="Missing"):
        scoring.summarize([record], {"model": True, "route": "original"}, ids)


def test_external_range_uses_only_fitting_events():
    from scripts import forecast_warning_review as audit

    train = [
        {"trajectory_id": "train_1", "inputs": {"flow": [2, 0]}},
        {"trajectory_id": "train_2", "inputs": {"flow": [0, 1]}},
    ]
    rows = [
        {"fold": i, "event": r["trajectory_id"], "status": "abstained"}
        for i, r in enumerate(train)
    ]
    flags = audit.group(rows, train)["range_flags"]
    assert flags["train_1"] == [{"driver": "flow", "fit": [0, 1], "schedule": [0, 2]}]
    assert not flags["train_2"]
    assert not audit.outside(train, {"flow": [0, 2]})


def test_warning_replay_and_clean_parent_splits(tmp_path, monkeypatch):
    from scripts import forecast_parent_sensitivity as sensitivity
    from scripts import forecast_warning_review as review
    from scripts import report_forecast_acceptance as report
    from scripts import score_forecast_acceptance as scoring
    from tests.test_integrated_training import _panel_run

    runner = study.study
    task = "phase_c_control"
    c, spec, examples = _case()
    rows = [
        deepcopy(examples[i % 3]) | {"trajectory_id": f"train_{i}"} for i in range(12)
    ]
    _panel_run(tmp_path, monkeypatch, c, spec, rows)

    def generate(contract, train, limit):
        assert len(train) in (9, 11, 12)
        return {
            "candidates": [spec],
            "provenance": [
                {"origin": "fixture", "spec_sha256": runner.content_hash(spec)}
            ],
        }

    # Force only the feature warning after a real, successful fit. The
    # independent numerical checks and masked forecast are left intact.
    fit = runner.engine.candidate_fitting.fit_candidate

    def warned(*a, **kw):
        res = fit(*a, **kw)
        assert res["decision"]["action"] == "retain"
        res["decision"] = {
            "action": "review_equations",
            "reasons": [study.POLICY["warning"]],
            "persistent": [{"kind": "peak"}],
        }
        return res

    monkeypatch.setattr(runner.engine.integrated_roster, "generate", generate)
    monkeypatch.setattr(runner.engine.candidate_fitting, "fit_candidate", warned)
    monkeypatch.setattr(
        runner.engine,
        "_menu",
        lambda *_: {"proposals": [], "kind": "none", "reason": "fixture"},
    )
    monkeypatch.setattr(scoring.independent, "audit", lambda *_: {"status": "verified"})
    source, root = tmp_path / "base", tmp_path / "analysis"
    runner.run(source, tasks=(task,))
    assert not list(source.glob("*/*/model.json"))
    scores = scoring.run(source, root, tasks=(task,))
    assert scores["cases"][task]["additional"]["count"] == 12
    assert scores["cases"][task]["additional"]["mean"] < 1e-12
    assert scores == scoring.run(source, root, tasks=(task,))
    sensitivity.run(root / "single", task, 1)
    review = review.run(root, root / "single", source)
    assert review["single"]["original"] == 0
    assert review["single"]["risk"]["count"] == 12
    page = report.render(root).read_text()
    assert "Break-even" in page and "data:image/png" in page
    assert not list(source.glob("*/*/model.json"))
    rows[0]["targets"]["y"][1] += 1
    with pytest.raises(ValueError, match="Stale"):
        sensitivity.choices(root / "single")
