"""Prospective guarded training and numerical recovery controls."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import candidate_fitting, guarded_fit, integrated_forecast
from autoformalism.research.fit_protection import ProtectedSearch
from autoformalism.research.staged_fit_search import Search
from autoformalism.staged_topology import content_hash
from scripts import run_integrated_training as training
from scripts import run_joint_rehearsal as rehearsal
from scripts import score_joint_rehearsal as scoring
from tests.test_candidate_fitting import _case
from tests.test_integrated_training import _panel_run
from tests.test_interval_domain import _case as _dip


@pytest.mark.parametrize(
    ("omit", "block"), [("train_2", "unexcited"), ("train_0", "no_match")]
)
def test_missing_schedule_stops_before_construction(tmp_path, monkeypatch, omit, block):
    contract, spec, rows = _case()
    rows[1]["inputs"]["d"][1] += 1
    launch = _panel_run(tmp_path, monkeypatch, contract, spec, rows)
    monkeypatch.setattr(
        training.joint_construction, "generate", lambda *_: pytest.fail("constructed")
    )
    root = tmp_path / "guarded"
    decision = launch(root, guarded=True, omit=(omit,))
    assert decision["reason"] == "insufficient_input_evidence"
    assert decision["input_opportunities"]["blockers"] == {"u": block}
    assert decision["fits"] == 0 and not any(decision["work"].values())
    assert not (root / "roster.json").exists() and not (root / "model.json").exists()
    assert sealed_read(root / "plan.json")["policy"]["joint"]
    before = deepcopy(decision)
    rows[int(omit[-1])]["targets"]["y"][-1] += 100
    assert launch(root, guarded=True, omit=(omit,)) == before
    with pytest.raises(ValueError, match=r"sealed|frozen"):
        launch(root, joint=True, omit=(omit,))


def test_guarded_rehearsal_scores_once_and_checks_unsampled_forecast(
    tmp_path, monkeypatch
):
    c, spec, train = _case()
    rows = [deepcopy(train[i % 3]) | {"trajectory_id": f"train_{i}"} for i in range(12)]
    _panel_run(tmp_path, monkeypatch, c, spec, rows)

    def roster(contract, events, limit):
        assert len(events) in (9, 12)
        return {
            "candidates": [spec],
            "provenance": [{"origin": "fixture", "spec_sha256": content_hash(spec)}],
        }

    monkeypatch.setattr(training.integrated_roster, "generate", roster)
    root, task = tmp_path / "search", "phase_c_control"
    frozen = rehearsal.run(root, tasks=(task,), guarded=True)
    assert len(frozen["decisions"]) == 5
    assert frozen == rehearsal.run(root, tasks=(task,), guarded=True)
    report = scoring.run(root, tasks=(task,))
    assert report == scoring.run(root, tasks=(task,))
    case = report["cases"][task]
    assert case["outcome"] == "conditional_forecast"
    assert case["forecast_review"]["forecasted"] == 12
    assert case["forecast_review"]["nmse"] < 1e-12
    model = sealed_read(root / task / "full" / "model.json")
    assert model["guarded"]

    # A new input integrates to zero on [0, 1], but dips by 1/4 at t = 1/2.
    signal = integrated_forecast.inputs(deepcopy(train[0]))
    signal["inputs"]["d"] = [-1, 1, 0, 0]
    signal["initial"]["y"] = 0.25 + 1e-6
    (safe,) = integrated_forecast.predict(model, [signal])
    assert safe["y"][0] == pytest.approx(safe["y"][1])
    signal["initial"]["y"] = 0.125
    with pytest.raises(ValueError, match="interval audit"):
        integrated_forecast.predict(model, [signal])


def test_coverage_abstention_remains_in_forecast_denominator(tmp_path, monkeypatch):
    c, spec, train = _case()
    rows = [deepcopy(train[i % 2]) | {"trajectory_id": f"train_{i}"} for i in range(8)]
    _panel_run(tmp_path, monkeypatch, c, spec, rows)
    root, task = tmp_path / "insufficient", "phase_c_control"
    rehearsal.run(root, tasks=(task,), guarded=True)
    case = scoring.run(root, tasks=(task,))["cases"][task]
    assert case["outcome"] == "abstain"
    assert case["forecast_review"]["expected"] == len(rows)
    assert case["forecast_review"]["forecasted"] == 0
    for fold in case["folds"].values():
        assert fold["reason"] == "insufficient_input_evidence"
        assert fold["attempts"] == 0


def test_domain_repair_preferred_even_when_a_response_remains_unresolved():
    report = {
        "nmse": 0.01,
        "reasons": ["u single-event contrast unresolved"],
        "contrasts": {"failures": ["u"]},
        "points": [],
    }
    domain = ["y interval domain"]
    anchor = {
        "start": 0,
        "interval": {"reasons": domain},
        "report": report | {"reasons": report["reasons"] + domain},
    }
    repair = {
        "start": 1,
        "interval": {"reasons": []},
        "report": report | {"nmse": 0.01001},
        "violations": [],
        "score": 0.2,
    }
    assert candidate_fitting._choose(anchor, [repair]) is repair
    # Hard event protections still apply when the domain issue is fixed.
    repair["violations"] = ["train_0/y"]
    assert candidate_fitting._choose(anchor, [repair]) is anchor


def test_domain_exchange_charges_both_solves_to_the_same_budget():
    # With an unseen dip the optimizer can converge on a domain violation.
    c, spec, params, row = _dip()
    row["targets"]["y"][1] = 0.25
    engine = Search(c, spec, [row], {"unused_inputs": [], "fixed": {}}, 100)
    reference = {
        "fit": {"parameters": params},
        "events": {"train_0": {"y": 4}},
        "nmse": 4,
        "per_target": {"y": 4},
        "points": [],
        "contrasts": {"pairs": []},
    }
    short = guarded_fit.solve(
        ProtectedSearch(engine, reference, [], 6), reference, [], params
    )
    assert short["terminal_matches"] and short["calls"] <= 6
    assert short["interval"]["reasons"] == ["y interval domain"]
    assert not short["domain_exchanges"]
    search = ProtectedSearch(engine, reference, [], 20)
    solved = guarded_fit.solve(search, reference, [], params)
    (first,) = solved["domain_exchanges"]
    assert first["interval"] == short["interval"]
    assert first["calls"] == search.calls < solved["calls"] <= search.limit
    assert first["jacobians"] < solved["jacobians"]
    assert solved["terminal_matches"] and not solved["interval"]["reasons"]
    assert solved["parameters"]["gain"] <= 0.5
    assert solved["feature_mse"] == pytest.approx(first["feature_mse"])
