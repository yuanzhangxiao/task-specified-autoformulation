"""Training-only continuation. Exercise numerical evidence separately from gates."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import candidate_recovery as study
from autoformalism.research import fit_recovery_protected as protection
from autoformalism.research import fit_recovery_stopping as stop
from autoformalism.staged_topology import content_hash
from scripts import run_candidate_recovery as cli
from tests.test_candidate_fitting import _case


def _source(d, calls=6):
    c, s, t = _case()
    r = study.api.fit_candidate(c, s, t, calls_per_start=calls)
    packet = {"contract": c, "train": t, "candidates": [s]}
    sealed_write(d / "demo-input.json", packet)
    plan = sealed_write(d / "plan.json", {"intake": {"demo": content_hash(packet)}})
    key = plan["artifact_sha256"]
    sealed_write(
        d / "demo-00.json", {"upstream": content_hash([key, "demo", 0, s]), "result": r}
    )
    sealed_write(
        d / "summary.json",
        {
            "plan": key,
            "training_only": True,
            "rows": [
                {"id": "demo-00", "decision": "continue_fit"},
                {"id": "other-01", "decision": "retain"},
            ],
        },
    )
    return study.load(d, "demo-00")


def test_study_resume_and_source_seal(tmp_path, monkeypatch):
    root = tmp_path / "dest"
    d = tmp_path / "src"
    _source(d)
    summary = cli.run(root, d, 1)
    assert [r["id"] for r in summary["rows"]] == ["demo-00"]
    result = study.sealed_read(root / "demo-00.json")["result"]
    assert result["training_only"]
    assert result["rare_block"] == ["b"]
    assert set(result["checks"]) == {"pooled", "rare_block", "joint"}
    assert result["search_calls"] == sum(
        s["calls"] for a in result["attempts"] for s in a["runs"]
    )
    assert all(
        a["report"]["fit"]["parameters"]["c"] == 0.4
        for a in result["attempts"]
        if "report" in a
    )
    monkeypatch.setattr(
        study, "run", lambda *_: pytest.fail("Refitted cached candidate")
    )
    assert cli.run(root, d, 1) == summary
    path = d / "demo-input.json"
    path.write_text(path.read_text().replace("train_2", "test_02"))
    with pytest.raises(ValueError):
        cli.run(root, d, 1)


def test_two_actual_starts_confirm_the_same_simple_problem(tmp_path):
    e, r, p = _source(tmp_path, 20)
    result = study.run(e, r, p, lambda n, u, f: f())
    assert result["numerical_agreement"]
    assert result["decision"]["action"] == "retain"
    assert result["nmse"] < 1e-15
    assert result["fit"]["parameters"]["b"] == pytest.approx(2.0)


def test_probe_gradient_and_conditioning(tmp_path):
    e, r, p = _source(tmp_path)
    ref, _ = study._reference(e, r, p)
    rare = r["support"]["rare_events"]
    block = protection.rare_block(e, ref, rare)
    assert block.free.sum() == 1 and e.free.sum() == 2
    assert protection.rare_block(e, ref, []) is None
    solver = protection.guarded(block, ref, rare, 80)
    zero = np.zeros(1)
    actual = solver.evaluate(zero, True)[2][0, 1]

    def loss(z):
        return solver.evaluate(z)[2][0, 0]

    assert actual == pytest.approx(
        (loss(zero + 1e-6) - loss(zero - 1e-6)) / 2e-6, rel=1e-5
    )
    assert protection.excess(np.array([0.0, 1.0]), 0.5).tolist() == [0.0, 0.0]
    assert protection.bounds(
        {"rmse": 3, "rms": 5, "predicted": 10, "observed": 10}
    ) == (0.6, 0.2)


def test_missing_first_start_uses_only_its_own_path(tmp_path):
    e, r, p = _source(tmp_path)
    r["attempts"][0]["parameters"] = None
    r["starts"][0]["a"] = -1.0
    initial = study.seeds(e, r, p)
    assert initial[0]["halvings"] > 0
    assert initial[0]["source"] == "original"
    assert initial[0]["parameters"]["a"] == -(0.5 ** initial[0]["halvings"])
    assert initial[0]["parameters"]["c"] == 0.4
    assert initial[1]["parameters"] == r["attempts"][1]["parameters"]


def test_wrong_split_is_rejected_before_solving(tmp_path):
    _source(tmp_path)
    with pytest.raises(ValueError):
        study.load(tmp_path, "../demo-00")
    with pytest.raises(ValueError):
        cli.run(tmp_path, tmp_path, 1)


def _pair(e, r, p):
    ref, curves = study._reference(e, r, p)
    point = {
        "start": 0,
        "stage": "joint",
        "seed_hash": "x",
        "success": True,
        "terminal_matches": True,
        "confirmed_from": "branch-x",
        "eligible": True,
        "parameters": {"x": 0.0},
        "terminal": {"x": 0.0},
        "violations": [],
        "report": ref,
        "curves": curves,
        "training_nmse": ref["nmse"],
        "coarse_loss": 0.1,
        "loss": 0.1,
    }
    return [
        point,
        deepcopy(point) | {"start": 1, "seed_hash": "y", "confirmed_from": "branch-y"},
    ]


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"terminal_matches": False}, "terminal_unconfirmed"),
        ({"terminal": {"x": 1}}, "terminal_unconfirmed"),
        ({"success": False, "stop": "budget"}, "terminal_unconfirmed"),
        ({"coarse_loss": 0.101}, "grid_unresolved"),
        ({"seed_hash": "x"}, "distinct_starts_missing"),
        ({"training_nmse": 100.0}, "training_nmse_disagreement"),
    ],
)
def test_terminal_requirements(tmp_path, change, reason):
    e, r, p = _source(tmp_path)
    trials = _pair(e, r, p)
    assert stop.assess(e, trials, [], "joint")["numerical_agreement"]
    trials[1].update(change)
    assert reason in stop.assess(e, trials, [], "joint")["reasons"]


def test_hidden_contrast_change_overrides_equal_losses(tmp_path):
    e, r, p = _source(tmp_path)
    trials = _pair(e, r, p)
    pairs = trials[0]["report"]["contrasts"]["pairs"]
    trials[1]["curves"][-1]["predicted"]["y"][2] += 0.045
    assert "contrast_fraction" in stop.assess(e, trials, pairs, "joint")["reasons"]
    trials[1]["curves"][-1]["time"][2] = 3.5
    with pytest.raises(ValueError, match="times"):
        stop.assess(e, trials, pairs, "joint")


def test_no_gate_bypass_or_restricted_promotion(tmp_path):
    e, r, p = _source(tmp_path)
    trials = _pair(e, r, p)
    trials[0]["violations"] = ["reversal"]
    check = stop.assess(e, trials, [], "joint")
    assert check["numerical_agreement"] and not check["preserved"]
    assert study._decision({"joint": check}, trials[0], {})[1] == "continue_fit"
    assert (
        study._decision({"rare_block": check}, {"stage": "rare_block"}, {})[1]
        == "continue_fit"
    )
    for a in trials:
        a.update(eligible=False, criterion=1.0)
    fallback = deepcopy(trials[0]) | {"criterion": 2.0}
    assert study._select(fallback, trials) is fallback


def test_interior_and_shared_warm_starts_are_not_confirmation(tmp_path):
    e, r, p = _source(tmp_path)
    trials = _pair(e, r, p)
    for duplicate in (None, trials[0]["confirmed_from"]):
        trials[1]["confirmed_from"] = duplicate
        verdict = stop.assess(e, trials, [], "joint")
        assert "ordinary_confirmation_missing" in verdict["reasons"]
        assert not verdict["numerical_agreement"]


def test_plateau_pauses_repeated_search_without_certifying_optimum(tmp_path):
    e, r, p = _source(tmp_path)
    trials = _pair(e, r, p)
    for a in trials:
        a.update(
            stop="budget",
            success=False,
            terminal=None,
            terminal_matches=False,
            continuation={
                "eligible": True,
                "diagnostic_stop": "budget",
                "initial": 0.1,
                "next": 0.09999,
            },
        )
    check = stop.assess(e, trials, [], "joint")
    assert not check["numerical_agreement"]
    policy = stop.advice({"joint": check}, trials, False, {})
    assert policy["plateau"] and policy["next"] == "pause_same_search"
    trials[0]["continuation"]["next"] = 0.08
    assert not stop.advice({"joint": check}, trials, False, {})["plateau"]
    assert study._decision({"joint": check}, trials[0], {})[1] == "continue_fit"
