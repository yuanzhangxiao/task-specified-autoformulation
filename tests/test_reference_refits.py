"""Numerical controls keep the fixed roster and isolate observations from fitting."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import diagnose_reference_losses as losses
from scripts import reference_equations as equations
from scripts import run_reference_refits as run
from scripts import score_reference_refits as score


def _basin(split):
    return [
        {
            "trajectory_id": f"{split}_000",
            "time": [0, 1, 2, 3, 4, 5],
            "targets": {"h_down": [0.2, 0.225, 0.255, 0.28, 0.30, 0.32]},
            "inputs": {
                "inflow_up": [1, 5, 6, 4, 1, 0],
                "inflow_down": [1, 1, 1, 1, 1, 1],
            },
            "auxiliaries": {},
            "covariates": {
                "crest_up": 0.1,
                "crest_down": 0.1,
                "area_up": 50,
                "area_down": 40,
                "initial_up": 0.2,
            },
        }
    ]


def test_resume_sealed_fit_and_validation_access(tmp_path, monkeypatch):
    calls = []

    def get_events(task, split):
        assert task == equations.BASIN
        if split == "val":
            assert (tmp_path / "frozen.json").is_file()
        calls.append(split)
        return _basin(split)

    monkeypatch.setattr(run, "events", get_events)
    monkeypatch.setattr(equations, "TASKS", {"basin": equations.BASIN})
    monkeypatch.setitem(run.BUDGET, "max_evaluations", 25)
    with pytest.raises(FileNotFoundError):
        score.score(tmp_path)
    assert not calls
    before = run.run(tmp_path)
    assert calls == ["train"] and len(before["fits"]) == 2
    for k in run.ARMS:
        monkeypatch.setitem(run.ARMS, k, lambda *a, **kw: pytest.fail("fit again"))
    assert run.run(tmp_path) == before
    result = score.score(tmp_path)
    assert calls[-1] == "val" and result == score.score(tmp_path)
    assert all(
        r["evaluations"] <= 25 and r["status"] == "scored" for r in result["rows"]
    )
    assert all(r["features"]["upstream_minimum"] >= 0 for r in result["rows"])
    path = tmp_path / "fits" / "basin-least_squares.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        score.score(tmp_path)
    assert calls[-1] == "train"


def test_interrupted_fit_preserves_completed_models_and_rejects_new_plan(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(run, "events", lambda _, split: _basin(split))
    monkeypatch.setattr(equations, "TASKS", {"basin": equations.BASIN})
    original = run.ARMS["least_squares"]

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setitem(run.ARMS, "least_squares", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.run(tmp_path)
    saved = sealed_read(tmp_path / "fits" / "basin-constrained.json")
    assert not (tmp_path / "frozen.json").exists()
    monkeypatch.setitem(run.ARMS, "least_squares", original)
    monkeypatch.setitem(
        run.ARMS, "constrained", lambda *a, **kw: pytest.fail("second fit")
    )
    assert (
        run.run(tmp_path)["fits"]["basin-constrained.json"] == saved["artifact_sha256"]
    )
    monkeypatch.setitem(run.BUDGET, "seed", 123)
    with pytest.raises(ValueError, match="changed"):
        run.frozen_inputs(tmp_path)


def test_split_boundaries_and_power_law():
    for split in ("test", "../val", ""):
        with pytest.raises(ValueError, match="Unknown"):
            run.events(equations.BASIN, split)
    train = _basin("train")
    case = equations.build("basin", train)
    assert case["balance"]["status"] == "pass"
    assert case["formula"]["parameters"] == {"k_outflow": 10.0, "k_overflow": 10.0}
    with pytest.raises(ValueError, match="train trajectory"):
        equations.build("basin", _basin("val"))


def test_weighting_skips_t0_and_uses_the_same_dip_threshold():
    a = {
        "trajectory_id": "train_000",
        "observed": {"I": [10, 8, 10]},
        "predicted": {"I": [11, 10, 10]},
    }
    b = {
        "trajectory_id": "train_001",
        "observed": {"I": [7, 6]},
        "predicted": {"I": [7, 5]},
    }
    rows = [a, b]
    result = score.errors(rows, {"I": 2.0})
    assert result["nmse"] == pytest.approx(0.375)
    assert score.dips(rows, 12.0, "training") == {
        "training_dips_observed": 1,
        "training_dips_captured": 0,
        "training_false_dips": 1,
    }
    with pytest.raises(ValueError, match="distinct"):
        score.errors([a, a], {"I": 1.0})


def test_gain_selection_can_disagree_without_reading_validation(monkeypatch):
    def evaluate(spec, fit, rows, split):
        assert split == "train"
        gain = fit["parameters"]["k"] ** 2
        return {"nmse": gain, "observed_nadir_mae": abs(1 - gain)}

    monkeypatch.setattr(losses, "check", evaluate)
    baseline = {"parameters": {"x": 0.1}, "scales": {"I": 1.0}}
    original = deepcopy(baseline)
    results = losses.profile({}, baseline, [])
    assert results["chosen"] == {"nmse": 0.0, "observed_nadir_mae": 1.0}
    assert baseline == original


def test_event_weighting_separates_nearly_static_events():
    import numpy as np

    obs = np.array([[2, 2 + 1e-12, 2], [0, 3, 1], [1, 0, 5]])
    pooled = losses.denominators(obs, "pooled")[:, 0]
    event = losses.denominators(obs, "event")[:, 0]
    np.testing.assert_allclose(pooled, obs.std())
    assert event[0] == pytest.approx(obs.std() * 1e-6)
    np.testing.assert_allclose(
        losses.denominators(obs, "flat_only")[:, 0], [event[0], pooled[1], pooled[2]]
    )
    np.testing.assert_allclose(
        losses.denominators(obs, "varying_only")[:, 0], [pooled[0], event[1], event[2]]
    )
    with pytest.raises(ValueError, match="variation"):
        losses.denominators(np.ones_like(obs), "pooled")
