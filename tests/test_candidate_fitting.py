"""Acceptance, failure and reproducibility tests for the public fitting boundary."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import candidate_fitting as api
from autoformalism.research import fit_protection
from autoformalism.research.fit_feedback import landmarks
from scripts import run_candidate_fitting as runner
from tests.test_staged_fitting import _example


def _case():
    contract, spec, train = _example()
    contract["required_inputs"] = ["u"]
    return contract, spec, train


def test_bound_at_intake_and_cannot_train_on_another_split(monkeypatch):
    contract, spec, train = _case()

    def forbidden(*_, **__):
        pytest.fail("Optimizer touched before gate")

    monkeypatch.setattr(api, "_Engine", forbidden)
    spec["graph"]["sources"]["y"].remove("u")
    spec["formula"]["equations"]["y"] = "a*d+c*v"
    del spec["formula"]["parameters"]["b"]
    result = api.fit_candidate(contract, spec, train)
    assert result["decision"]["action"] == "repair_path"
    assert "u" in result["support"]["missing_inputs"]
    assert result["fit"] is None and result["search_calls"] == 0
    for bad in ("val_1", "test_0", "train_0"):
        train[-1]["trajectory_id"] = bad
        with pytest.raises(ValueError, match="unique train"):
            api.fit_candidate(contract, spec, train)


def test_validated_formula_required_even_on_a_repair():
    contract, spec, train = _case()
    spec["formula"]["equations"]["y"] = "undeclared(u)"
    with pytest.raises(ValueError):
        api.fit_candidate(contract, spec, train)


def test_exact_recovery_does_not_confuse_single_event_with_global_evidence():
    args = _case()
    copy = deepcopy(args)
    result = api.fit_candidate(*args, calls_per_start=90)
    assert args == copy
    assert result["decision"]["action"] == "retain"
    assert result["selected"]["stage"] == "pooled"
    assert result["information"]["concentrated"]["b"]["event"] == "train_2"
    assert result["fit"]["parameters"] == pytest.approx({"a": 1, "b": 2, "c": 0.4})
    assert result["numerical_agreement"] and len(result["attempts"]) == 2
    assert result["starts"][0] != result["starts"][1]
    assert result["starts"][0]["c"] == result["starts"][1]["c"]
    assert all(
        a["report"]["contrasts"]["inputs"]["u"]["status"] == "adequate"
        for a in result["attempts"]
    )
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_no_information_is_distinct_from_missed_intervention():
    contract, spec, train = _case()
    contract["required_inputs"] = ["v"]
    result = api.fit_candidate(contract, spec, train)
    assert result["decision"]["action"] == "insufficient_excitation"
    assert result["decision"]["reasons"] == ["v"]
    assert result["nmse"] < 1e-15


def test_bad_contrast_refits_even_when_overall_loss_passes():
    c, s, rows = _case()
    rows[-1]["targets"]["y"] = [3, 4.5, 6.5, 8]
    r = api.fit_candidate(c, s, rows, calls_per_start=150)
    assert r["nmse"] < 0.01 and r["protected_needed"]
    assert r["decision"]["action"] == "review_input"
    assert r["feedback"]["rare_mismatch"]["driver"] == "u"
    assert r["numerical_agreement"] and not r["feedback"]["equation_review_requested"]
    assert [a["stage"] for a in r["attempts"]] == ["pooled"] * 2 + ["protected"] * 2
    assert all(a["jacobians"] > 0 for a in r["attempts"][2:])


def test_protected_refit_accepts_improvement_but_rechecks_caps():
    c, s, rows = _case()
    for i, row in enumerate(rows):
        row["targets"]["y"] = [3, 6 + (i == 2), 8 + 2 * (i == 2), 6 + 2 * (i == 2)]
    r = api.fit_candidate(c, s, rows, calls_per_start=150)
    assert r["selected"]["stage"] == "protected"
    base = min(r["attempts"][:2], key=api._rank)["report"]
    assert r["limits"] == fit_protection.limits(base)
    for a in r["attempts"][2:]:
        assert a["report"]["point_error"] < 0.9 * base["point_error"]
        assert not a["violations"]
    trial = deepcopy(base)
    worst = max(base["events"], key=lambda k: base["events"][k]["y"])
    trial["events"][worst]["y"] += 1e-5
    assert f"{worst}/y" in fit_protection.violations(base, trial)
    trial["events"][worst]["y"] -= 1e-5
    trial["reasons"].append("lost a mechanism")
    assert fit_protection.violations(base, trial) == ["lost a mechanism"]
    assert r["decision"]["persistent"]


def test_budget_stops_never_imply_equation_repair():
    c, s, rows = _case()
    result = api.fit_candidate(c, s, rows, calls_per_start=6)
    assert result["decision"]["action"] == "continue_fit"
    assert not result["numerical_agreement"] and result["search_calls"] <= 12
    assert not result["decision"]["persistent"]
    assert not result["feedback"]["equation_review_requested"]
    for i in range(2):
        assert sum(a["calls"] for a in result["attempts"] if a["start"] == i) <= 6


@pytest.mark.parametrize("bad", [0, 5, True, 2.5])
def test_reject_invalid_budget(bad):
    with pytest.raises(ValueError, match="calls"):
        api.fit_candidate(*_case(), calls_per_start=bad)


def test_reversal_uses_real_time_and_requires_repetition():
    t = np.arange(21)
    y = np.interp(t, [0, 4, 10, 16, 20], [0, 2, 1, 4, 2])
    p = np.interp(t, [0, 16, 20], [0, 4, 2])
    curves = [
        {
            "time": (t * 3).tolist(),
            "trajectory_id": f"train_{j}",
            "observed": {"y": y.tolist()},
            "predicted": {"y": p.tolist()},
        }
        for j in range(2)
    ]
    assert not landmarks(curves[:1], {"y": 1})[0]
    points, events = landmarks(curves, {"y": 1})
    assert events[0]["observed_pair"]["times"] == [12, 30, 48]
    assert not events[0]["reversal_retained"]
    assert [r["kind"] for r in points[:3]] == ["first_peak", "trough", "second_peak"]
    curves[1]["predicted"]["y"] = y.tolist()
    assert not landmarks(curves, {"y": 1})[0]


def test_both_starts_and_both_objectives_must_agree():
    a = {
        "report": {},
        "start": 0,
        "terminal_matches": True,
        "training_nmse": 0.12,
        "score": 0.2,
    }
    b = a | {"start": 1}
    assert api._agreement([a, b], 2)
    for change in (
        {"start": 0},
        {"terminal_matches": False},
        {"violations": ["overall"]},
        {"score": 0.22},
        {"training_nmse": 0.13},
    ):
        assert not api._agreement([a, b | change], 2)


def test_restarts_are_sealed_and_tamper_evident(tmp_path, monkeypatch):
    c, s, train = _case()
    packet = {"contract": c, "candidates": [s], "train": train}
    monkeypatch.setattr(runner.fitting_intake, "prepare", lambda *args: packet)
    monkeypatch.setattr(runner, "_identity", lambda: {"src": "code"})
    result = runner.run(tmp_path, ["basin"])
    assert result["rows"][0]["decision"] == "retain"
    assert result["rows"][0]["structural_error"] == {
        "status": "complete",
        "action": "no_exclusion_proved",
        "training_nmse_lower_bound": 0.0,
        "mean_excluded": False,
        "pointwise_excluded": False,
    }
    monkeypatch.setattr(
        runner, "fit_candidate", lambda *a, **k: pytest.fail("recomputed")
    )
    assert runner.run(tmp_path, ["basin"]) == result
    with pytest.raises(ValueError, match="differs"):
        runner.run(tmp_path, ["basin"], seed=34)
    path = tmp_path / "basin-00.json"
    record = json.loads(path.read_text())
    record["result"]["fit"]["parameters"]["b"] = 8
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="digest"):
        runner.run(tmp_path, ["basin"])


def test_reversal_support_does_not_count_exact_or_tiny_levels_as_signed_errors():
    points = [
        {
            "trajectory_id": f"train_{j}",
            "target": "x",
            "index": 0,
            "kind": "trough",
            "error": err,
            "floor": 0.01,
        }
        for j, err in enumerate([0, -0.001, -0.3, -0.4])
    ]
    assert api._persistent([{"points": points}]) == points[2:]
    assert not api._persistent([{"points": points}, {"points": points[:3]}])


def test_input_clamping_and_balance_follow_the_actual_fit_grid(monkeypatch):
    _, s, rows = _case()
    model = api.solver._Rollout
    seen = []

    def trace(graph, formula, names, steps):
        seen.append(steps)
        return model(graph, formula, names, steps)

    monkeypatch.setattr(api.solver, "_Rollout", trace)
    fit = {
        "parameters": s["formula"]["parameters"],
        "scales": {"y": 1},
        "rk4_substeps": 8,
    }
    api.gates._response(s, fit, rows, "u")
    assert seen == [8, 16]
    case = runner.fitting_intake.prepare("basin")
    spec = case["candidates"][0]
    fit = {
        "parameters": spec["formula"]["parameters"],
        "scales": {"h_down": 1},
        "rk4_substeps": 4,
    }
    report = api.gates.replay(spec, fit, case["train"], "train", case["contract"])
    assert [g["substeps"] for g in report["features"]["balance"]["grids"]] == [4, 8]


def test_guards_include_nonmandatory_responses_on_reference_grid():
    c, s, rows = _case()
    c["required_inputs"] = []
    e = api._Engine(c, s, rows, api.analyze_support(c, s, rows), 100)
    start = api._pooled(e, 100)[0]
    ref = start["report"]
    search = fit_protection.ProtectedSearch(e, ref, [], 20)
    assert not search.pairs and search.contrasts
    assert len(search.contrasts) == sum(
        p["adequate"] for p in ref["contrasts"]["pairs"]
    )
    assert not any(p["mandatory"] for p in ref["contrasts"]["pairs"])
    trials = api._refit(e, [start], ref, [], 20)
    assert trials[0]["steps"] == 2 * start["steps"]
    changed = deepcopy(start)
    changed["start"] = 1
    changed["objective"] = 1.0
    assert not api._agreement([start, changed], 2)


def test_failure_to_replay_withholds_selection_and_reports_cause(monkeypatch):
    monkeypatch.setattr(api._Engine, "replay", lambda self, point: None)
    result = api.fit_candidate(*_case(), calls_per_start=30)
    assert not result["numerical_agreement"]
    assert result["feedback"]["action"] == "continue_fit"
    assert result["fit"] is None
    assert result["feedback"]["generalization_assessed"] is False


def test_replay_slack_is_internal_and_external_threshold_is_unchanged():
    from autoformalism.research.input_contrast_revision import adequate
    from tests.test_feature_refit import _problem

    model, _ = _problem(paired=True)
    z = np.zeros(len(model.names))
    initial = model.evaluate(z, True)[2]
    model.contrast_reserve = fit_protection.ProtectedSearch.contrast_reserve
    modified = model.evaluate(z, True)[2]
    assert 0 < model.contrast_reserve < 1e-3
    np.testing.assert_array_equal(modified[:-2], initial[:-2])
    np.testing.assert_array_equal(modified[:, 1:], initial[:, 1:])
    np.testing.assert_allclose(
        initial[-2:, 0] - modified[-2:, 0], model.contrast_reserve
    )
    pair = {"rms": 1.0, "rmse": 0.5, "observed": 1.0, "predicted": 1.0}
    assert adequate({"pairs": [pair]}, 1.0)
    assert not adequate({"pairs": [pair | {"rmse": 0.5 + 1e-12}]}, 1.0)


def test_reference_rechecked_before_comparing_protected_losses(monkeypatch):
    c, s, train = _case()
    e = api._Engine(c, s, train, api.analyze_support(c, s, train), 100)
    shot = api._pooled(e, 100)[0]
    original = shot["report"]
    original["events"]["train_0"]["y"] = 1e-6
    trial = api._refit(e, [shot], original, [], 30)[0]
    assert trial["comparison"]["steps"] == trial["steps"] == 4
    assert trial["comparison"]["limits"]["events"]["train_0"]["y"] < 1e-12
    monkeypatch.setattr(e, "replay", lambda point: None)
    failed = api._refit(e, [shot], original, [], 30)
    assert failed[0]["stop"] == "reference_replay_failed"
    assert failed[0]["calls"] == 0
    assert not api._agreement(failed, 1)
