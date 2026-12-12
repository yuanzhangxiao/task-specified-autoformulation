"""Renamed signals, diagnosis under ambiguity, protected rollouts and receipts."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from autoformalism.research import input_contrast_revision as policy
from autoformalism.research import trajectory_function_fitting as solver
from scripts import run_input_revision as train
from scripts import score_input_revision as score


def _fixture():
    u = [0, 0, 2, 1, 0, 0]
    acc = (4 * np.r_[0, np.cumsum(np.add(u[1:], u[:-1]) / 2)]).tolist()
    records = []
    for index, active in enumerate([True, False]):
        records.append(
            {
                "trajectory_id": f"train_X{index}",
                "time": [0, 1, 2, 3, 4, 5],
                "inputs": {"feed": [1.0] * 6, "lift": u if active else [0.0] * 6},
                "targets": {"y": acc if active else [0.0] * 6, "w": [0.0] * 6},
                "auxiliaries": {"other": [0, 0, index, 0, 0, 0]},
                "covariates": {},
            }
        )
    contract = {
        "required_inputs": ["feed", "lift"],
        "required_paths": [{"source": "feed"}],
    }
    spec = {
        "graph": {
            "variable_types": {"y": "differential", "w": "differential"},
            "sources": {"y": ["y"], "w": ["feed", "w"]},
            "initializers": {
                k: {"mode": "observed_initial", "channel": k} for k in ("y", "w")
            },
        },
        "formula": {
            "equations": {"y": "base*y", "w": "feed-1-w"},
            "parameters": {"base": 0.0},
            "initializers": {},
        },
        "evidence": {"memory_drivers": {}},
    }
    curves = [
        {
            "trajectory_id": r["trajectory_id"],
            "time": r["time"],
            "observed": r["targets"],
            "predicted": {"y": [0.0] * 6, "w": [0.0] * 6},
        }
        for r in records
    ]
    parent = {
        "curves": curves,
        "parameters": {"base": 0.0},
        "scales": {"y": 5.0, "w": 1.0},
    }
    audit = {"features": {"external_inputs_by_target": {"w": ["feed"], "y": []}}}
    return records, contract, spec, parent, audit


def test_pair_orientation_contrast_and_novel_target():
    rows, contract, _, parent, audit = _fixture()
    finding = policy.diagnose(contract, rows, parent, audit)
    assert finding["status"] == "revise" and finding["target"] == "y"
    assert finding["driver"] == "lift"
    assert finding["pairs"] == policy.matched_pairs(rows[::-1], "lift")
    (pair,) = finding["targets"]["y"]["pairs"]
    assert pair["start"] == 2 and pair["peak_time"] == 4 and pair["observed"] == 12
    assert pair["on"] == "train_X0" and pair["changed_auxiliaries"] == ["other"]
    assert not policy.adequate(finding["targets"]["y"], 5)
    rows[0]["trajectory_id"] = "val_X0"
    with pytest.raises(ValueError, match="train"):
        policy.diagnose(contract, rows, parent, audit)


@pytest.mark.parametrize(
    "cause",
    [
        "unexcited",
        "two_drivers",
        "no_difference",
        "initial",
        "other_start",
        "missing_driver",
    ],
)
def test_ambiguous_or_uninformative_cannot_qualify(cause):
    rows, contract, _, parent, audit = _fixture()
    first = rows[0]
    if cause == "unexcited":
        first["inputs"]["lift"] = [0.0] * 6
    elif cause == "two_drivers":
        first["inputs"]["feed"][-1] = 2
    elif cause == "no_difference":
        first["targets"]["y"] = [0.0] * 6
    elif cause == "initial":
        first["targets"]["w"][0] = 4
    elif cause == "other_start":
        first["auxiliaries"]["other"][0] = 4
    elif cause == "missing_driver":
        contract["required_inputs"].append("unknown")
    assert policy.diagnose(contract, rows, parent, audit)["status"] == "abstain"


@pytest.mark.parametrize("form", policy.FORMS)
def test_nested_addition_chooses_renamed_signal_and_preserves_original(form):
    rows, contract, spec, parent, audit = _fixture()
    finding = policy.diagnose(contract, rows, parent, audit)
    original = deepcopy(spec)
    child = policy.edit(spec, parent, finding, form, {"revisionGain0"})
    assert spec == original
    assert "revisionGain0" not in child["formula"]["parameters"]
    result = policy.fit_edit(child, parent, finding["pairs"], rows)
    assert (
        result["status"] == "fitted"
        and result["evaluations"] <= policy.POLICY["gain_calls"]
    )
    assert result["parameters"]["base"] == 0
    if form == "direct":
        assert result["parameters"]["revisionxGain0"] == pytest.approx(4)
    model = solver._Rollout(child["graph"], child["formula"], ["y", "w"], 4)
    records = [model.record(r) for r in solver._rows(rows, "train")]
    (active, _), (control, _) = model.run(
        records, [result["parameters"][p] for p in model.parameters]
    )
    assert np.max(active[0]) > 0
    assert np.max(abs(control)) == 0
    assert np.max(abs(active[1])) == 0


def test_guard_requires_peak_and_trajectory():
    assert policy.adequate(
        {"pairs": [{"rmse": 0.1, "rms": 2, "predicted": -3, "observed": -3}]}, 2
    )
    for pred, error in [(3, 0), (-3, 2), (-2, 0)]:
        row = {"rmse": error, "rms": 2, "predicted": pred, "observed": -3}
        assert not policy.adequate({"pairs": [row]}, 2)


def test_resume_without_profiles_or_held_out_files(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Tried to read the evaluation profile")

    monkeypatch.setattr(train.base, "_contract", forbidden)
    monkeypatch.setattr(train.base, "load_direction_rules", forbidden)
    monkeypatch.setattr(train.base, "load_pathway_contract", forbidden)
    # Give the worker a directory with no other packet files.
    packet = tmp_path / "unnamed"
    packet.mkdir()
    for f in ("proposer_prompt.txt", "train.json"):
        (packet / f).symlink_to((train.PACKET / f).resolve())
    root = tmp_path / "run"
    with pytest.raises(FileNotFoundError):
        score.score(root, packet, tmp_path)
    monkeypatch.setattr(train.base, "LIMIT", 1)
    monkeypatch.setitem(train.base.BUDGET, "max_evaluations", 6)
    frozen = train.run(packet, root)
    assert frozen["selection"] is None
    assert score.score(root, packet, tmp_path)["status"] == "abstained"
    monkeypatch.setattr(train.base, "_fit", forbidden)
    assert train.run(packet, root) == frozen
    with pytest.raises(ValueError, match="workers"):
        train.run(packet, root, workers=0)
    monkeypatch.setitem(policy.POLICY, "gain_calls", 3)
    with pytest.raises(ValueError, match="changed"):
        train.run(packet, root)
    monkeypatch.setitem(policy.POLICY, "gain_calls", 100)
    Path(root / "fits" / "parent-01.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        train.verified(packet, root)


def test_holdout_identity_requires_same_events_and_observations():
    _, _, _, parent, _ = _fixture()
    curves = parent["curves"]
    assert score.max_difference(curves, curves)["train_X0"]["y"] == 0
    with pytest.raises(ValueError, match="observations"):
        score.max_difference(curves, curves[::-1])
    changed = deepcopy(curves)
    changed[0]["observed"]["w"][2] = 77
    with pytest.raises(ValueError, match="observations"):
        score.max_difference(curves, changed)


def test_matched_failure_moves_to_another_equation_when_data_change():
    rows, contract, spec, parent, audit = _fixture()
    spec["formula"]["equations"]["w"] = "feed-1"
    spec["graph"]["sources"]["w"] = ["feed"]
    trajectories = rows[0]["targets"]
    trajectories["w"], trajectories["y"] = trajectories["y"], trajectories["w"]
    finding = policy.diagnose(contract, rows, parent, audit)
    assert finding["target"] == "w"
    child = policy.edit(spec, parent, finding, "direct", set())
    assert "lift" in child["graph"]["sources"]["w"]
    assert child["formula"]["equations"]["y"] == spec["formula"]["equations"]["y"]
    result = policy.fit_edit(child, parent, finding["pairs"], rows)
    assert result["parameters"]["revisionGain0"] == pytest.approx(4)
    audit["features"]["external_inputs_by_target"]["y"] = ["lift"]
    assert policy.diagnose(contract, rows, parent, audit)["status"] == "abstain"


def test_new_input_guard_rejects_zero_gains_and_a_damaged_control(monkeypatch):
    rows, contract, spec, parent, audit = _fixture()
    finding = policy.diagnose(contract, rows, parent, audit)
    child = policy.edit(spec, parent, finding, "direct", set())
    fit = policy.fit_edit(child, parent, finding["pairs"], rows)
    contract["target_domains"] = {"y": "nonnegative", "w": "nonnegative"}

    def earlier_checks(contract, spec, fit, rows):
        return {
            "features": {"external_inputs_by_target": fit["effective_sources"]},
            "reasons": [],
        }

    monkeypatch.setattr(policy.checks, "training_checks", earlier_checks)
    assert not policy.validate_edit(contract, child, fit, finding, parent, rows)[
        "reasons"
    ]
    zero = deepcopy(fit)
    zero["parameters"]["revisionGain0"] = 0
    zero["effective_sources"]["y"] = []
    reasons = policy.validate_edit(contract, child, zero, finding, parent, rows)[
        "reasons"
    ]
    assert "missing effective external input" in reasons
    assert "unresolved input response" in reasons
    bad = deepcopy(parent)
    bad["curves"][1]["predicted"]["y"][-1] = 1
    reasons = policy.validate_edit(contract, child, fit, finding, bad, rows)["reasons"]
    assert any("identity" in r for r in reasons)


def test_scoring_requires_training_freeze_even_if_profiles_exist(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Loaded a reviewed profile without a frozen decision")

    monkeypatch.setattr(score.base, "_contract", forbidden)
    with pytest.raises(FileNotFoundError, match=r"frozen\.json"):
        score.score(tmp_path, train.PACKET, train.base.ROOT)


def test_report_only_renders_the_sealed_choice(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts.report_input_revision import render

    plan = sealed_write(tmp_path / "plan.json", {})
    frozen = sealed_write(
        tmp_path / "frozen.json",
        {"selection": None, "edits": {}, "plan": plan["artifact_sha256"]},
    )
    sealed_write(
        tmp_path / "scores.json",
        {
            "chosen": None,
            "frozen": frozen["artifact_sha256"],
            "test_data_opened": False,
        },
    )
    assert "abstained" in render(tmp_path).read_text()
    (tmp_path / "scores.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        render(tmp_path)
