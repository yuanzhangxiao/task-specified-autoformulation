"""Evidence gates remain scoped to the current task, family and observations."""

from copy import deepcopy

import pytest

from autoformalism.research import candidate_fitting, integrated_recovery
from scripts import audit_training_actions as audit
from scripts import report_training_actions as report
from scripts import training_actions as actions
from tests.test_candidate_fitting import _case
from tests.test_integrated_training import _panel_run


def _nonlinear():
    contract, spec, rows = _case()
    for i, r in enumerate(rows):
        r["inputs"]["u"] = [0, i, 0, 0]
        r["targets"]["y"] = [
            3,
            4.5 + 0.05 * i,
            6 + 0.1 * i,
            7 + 0.1 * i + (8 if i == 1 else 0),
        ]
    return contract, spec, rows


def test_guarded_mean_proof_stops_before_search_or_retry(monkeypatch):
    c, s, rows = _nonlinear()
    before = deepcopy((c, s, rows))
    monkeypatch.setattr(
        candidate_fitting, "_Engine", lambda *_: pytest.fail("optimization")
    )
    result = candidate_fitting.fit_candidate(c, s, rows, guarded=True)
    assert result["decision"]["action"] == "repair_structure"
    assert result == candidate_fitting.fit_candidate(
        c, s, rows, guarded=True, diagnose_structure=False
    )
    proof = result["structural_error"]
    assert proof["training_nmse_lower_bound"] > proof["mean_limit"]
    assert proof["witnesses"]["y"][0]["relation"] == "linear_combination"
    retry = integrated_recovery.retry(c, s, rows, result)
    assert (
        retry["status"] == "skipped"
        and retry["search_calls"] == result["search_calls"] == 0
    )
    assert (c, s, rows) == before


def _joint_fixture(tmp_path, monkeypatch, contract, spec, rows):
    launch = _panel_run(tmp_path, monkeypatch, contract, spec, rows)

    # Joint search adds data-derived obligations to its copy of the contract.
    def roster(guided, train, limit):
        assert limit == 1 and guided["targets"] == contract["targets"]
        return {
            "candidates": [spec],
            "provenance": [
                {"origin": "fixture", "spec_sha256": audit.content_hash(spec)}
            ],
        }

    monkeypatch.setattr(audit.engine.integrated_roster, "generate", roster)
    return launch


def _record(label="p00", **changes):
    return {
        "id": label,
        "action": "retain",
        "nmse": 0.03,
        "information": "weak",
        "admission": [],
        "reasons": [],
        "numerical_agreement": True,
        "structural_error": {
            "training_only": True,
            "status": "complete",
            "mean_limit": 0.1,
            "mean_excluded": False,
            "pointwise_excluded": False,
            "training_nmse_lower_bound": 0,
        },
    } | changes


def _decision(*parents):
    return {
        "status": "abstained",
        "reason": "no_eligible_fit",
        "branches": [{"parent": p, "trials": []} for p in parents],
    }


def test_proof_through_guarded_launcher_without_an_optimizer(tmp_path, monkeypatch):
    c, s, rows = _nonlinear()
    launch = _joint_fixture(tmp_path, monkeypatch, c, s, rows)
    monkeypatch.setattr(
        candidate_fitting, "_Engine", lambda *_: pytest.fail("optimized")
    )
    root = tmp_path / "study"
    decision = launch(root, guarded=True)
    route = decision["disposition"]
    assert route["status"] == "model_data_incompatible"
    assert route["action"] == "revise_equations_or_initialization"
    assert route["scope"] == "examined_families"
    assert route["candidates"]["p00"]["witnesses"]["y"]
    assert not any(decision["work"].values())
    assert not (root / "model.json").exists()
    assert decision == launch(root, guarded=True)


def test_do_not_generalize_proof_to_unresolved_family():
    p = _record(action="repair_structure", nmse=None, numerical_agreement=False)
    p["structural_error"].update(mean_excluded=True, training_nmse_lower_bound=0.3)
    q = _record("p01", action="continue_fit", numerical_agreement=False)
    q["structural_error"].update(
        pointwise_excluded=True, training_nmse_lower_bound=0.006
    )
    original = _decision(p, q)
    before = deepcopy(original)
    route = actions.decide(original)
    assert route["status"] == "numerically_unresolved"
    assert route["candidates"]["p00"]["status"] == "model_data_incompatible"
    assert route["candidates"]["p01"]["local_exclusion"]
    assert route["focus"] == ["p01"]
    assert route["action"] == "recover_same_equations"
    assert not route["change_specification"] and route["additional_search_calls"] == 0
    assert before == original
    assert actions.decide(_decision(q, p)) == route


def test_feature_review_does_not_absorb_arbitrary_mismatch_or_issue_forecast():
    p = _record(
        action="review_equations",
        admission=["review_equations"],
        reasons=["repeated same-sign feature error"],
    )
    assert actions.decide(_decision(p))["status"] == "feature_warning"
    assert actions.candidate(p | {"nmse": 0.2})["status"] == "empirical_mismatch"
    p["admission"].append("failed independent check")
    assert actions.decide(_decision(p))["status"] == "empirical_mismatch"
    assert (
        actions.candidate(_record(audit={"reasons": ["regressed"]}))["status"]
        == "trial_rejected"
    )
    assert (
        actions.candidate(_record(information="unresolved"))["status"]
        == "numerically_unresolved"
    )


def test_missing_observation_and_conflicting_clause_are_distinct(tmp_path, monkeypatch):
    c, s, rows = _case()
    launch = _joint_fixture(tmp_path, monkeypatch, c, s, rows)
    d = launch(tmp_path / "missing", guarded=True, omit=("train_2",))
    assert d["disposition"]["requests"][0]["reason"] == "unexcited"
    assert d["disposition"]["status"] == "insufficient_data" and d["fits"] == 0
    assert (
        launch(tmp_path / "available", guarded=True, calls=90)["disposition"]["status"]
        == "selected"
    )
    c["forbidden_inputs"] = ["u"]
    result = launch(tmp_path / "conflict", guarded=True)
    assert result["disposition"]["status"] == "specification_conflict"
    assert result["disposition"]["reasons"] == ["conflicting_input_roles"]
    assert not result["disposition"]["change_specification"]


def test_signal_below_floor_and_schedule_check():
    p = _record(action="insufficient_excitation", reasons=["drive"])
    d = _decision(p)
    route = actions.decide(d, schedule={"blockers": {}})
    assert route["requests"][0]["reason"] == "insufficient_signal"
    blocked = {"blockers": {"drive": "no_match"}}
    assert actions.decide(d, schedule=blocked)["requests"][0]["reason"] == "no_match"
    with pytest.raises(ValueError, match="Changed"):
        actions.decide(d | {"input_opportunities": blocked}, schedule={"blockers": {}})


def test_contradictory_and_ambiguous_receipts_fail_closed():
    p = _record()
    with pytest.raises(ValueError, match="Duplicate"):
        actions.decide(_decision(p, p))
    with pytest.raises(ValueError, match="Unknown"):
        actions.candidate(_record(action="new-kind"))
    selected = {
        "status": "selected",
        "id": p["id"],
        "branches": _decision(p)["branches"],
    }
    with pytest.raises(ValueError, match="insufficient"):
        actions.decide(selected, schedule={"blockers": {"u": "constant"}})
    p["structural_error"]["training_nmse_lower_bound"] = 0.2
    with pytest.raises(ValueError, match="Inconsistent"):
        actions.decide(selected)
    p["structural_error"]["mean_excluded"] = True
    with pytest.raises(ValueError, match="failed admission"):
        actions.decide(selected)
    p["structural_error"]["training_only"] = False
    with pytest.raises(ValueError, match="Invalid"):
        actions.decide(selected)


def test_replay_and_reverify_original_receipts(tmp_path, monkeypatch):
    c, s, rows = _case()
    launch = _joint_fixture(tmp_path, monkeypatch, c, s, rows)
    original = tmp_path / "training"
    d = launch(original, guarded=True)
    # Use the synthetic fixture's single parent, leaving all other limits fixed.
    monkeypatch.setitem(audit.score.run_joint_rehearsal.POLICY, "parents", 1)
    root = tmp_path / "replay"
    data = audit.run(original, root, controls=True)
    assert data["cases"]["."]["disposition"] == d["disposition"]
    assert data["counts"]["omission_controls"] == len(c["external_inputs"])
    assert data == audit.run(original, root, controls=True)
    out = tmp_path / "report.html"
    report.render([root], out)
    html = out.read_text()
    assert html.count("<details>") == 1 and "Selected" in html
    assert html.count("class='line'") == len(c["external_inputs"])
    with pytest.raises(ValueError, match="separate"):
        audit.run(original, original / "replay")
    stale = deepcopy(d)
    stale["branches"][0]["parent"]["nmse"] = 1.0
    with pytest.raises(ValueError, match="chosen fit"):
        audit._check_receipts(original, stale)
    fit = original / "fits" / "p00.json"
    fit.write_text(fit.read_text().replace('"result":', '"changed":'))
    with pytest.raises(ValueError):
        audit.run(original, root, controls=True)


def test_more_numerical_work_can_settle_the_same_equation(tmp_path, monkeypatch):
    launch = _joint_fixture(tmp_path, monkeypatch, *_case())
    small = launch(tmp_path / "small", guarded=True, calls=6)
    enough = launch(tmp_path / "enough", guarded=True, calls=90)
    assert small["disposition"]["status"] == "numerically_unresolved"
    assert enough["disposition"]["status"] == "selected" and enough["nmse"] < 1e-12
    assert (
        small["branches"][0]["parent"]["spec_sha256"]
        == enough["branches"][0]["parent"]["spec_sha256"]
    )
