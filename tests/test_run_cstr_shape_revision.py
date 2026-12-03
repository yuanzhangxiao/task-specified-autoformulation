"""Exercise training-only allocation, protection, and the validation barrier."""

from types import SimpleNamespace

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import run_cstr_shape_revision as run


def _synthetic(root, monkeypatch, *, constant=False, break_refit=False):
    """Create a small intervention experiment with known shape and repair."""
    ids = [f"train_{i:03d}" for i in range(16)]
    confirm = ids[3::4]
    discovery = ids[1::4]
    fit = ids[::2]
    inv = {
        k: {"complexity": n, "equation": k}
        for n, k in enumerate([run.candidates.CONTROL, "extra"])
    }
    plan = sealed_write(
        root / "plan.json",
        {
            "public_roles": {"targets": ["T"]},
            "split": {
                "refit": sorted(fit + discovery),
                "fit": fit,
                "discovery": discovery,
                "confirmation": confirm,
                "deployment": ids,
            },
            "inventory": inv,
            "policy_families": {
                "inherited": [run.candidates.CONTROL],
                "extended": list(inv),
            },
            "acceptance": {"maximum_mean_event_nmse": 0.1},
        },
    )
    t = list(range(21))
    curve = [300.0 if constant else 300.0 + min(v, 20 - v) for v in t]
    rows = {
        k: SimpleNamespace(trajectory_id=k, time=t, targets={"T": curve})
        for k in [*ids, "val_000"]
    }
    history = []

    def read(split):
        history.append(split)
        return {k: v for k, v in rows.items() if k.startswith(split + "_")}

    def fit_fake(root, plan, key, stage, events, data):
        assert all(k.startswith("train_") for k in events)
        return {
            "artifact_sha256": str((key, stage, len(events))),
            "result": {
                "valid": True,
                "model": {
                    "key": key,
                    "scale_K": 2.0,
                    "accurate": key == "extra"
                    and (not break_refit or len(events) != 16),
                },
            },
        }

    def forecast(model, x):
        assert set(x) == {"time", "T0"}
        return {"T": curve if model["accurate"] else [x["T0"]] * len(x["time"])}

    monkeypatch.setattr(run, "_public", read)
    monkeypatch.setattr(run, "_fit", fit_fake)
    monkeypatch.setattr(
        run.candidates, "inputs", lambda row: {"time": row.time, "T0": 300.0}
    )
    monkeypatch.setattr(run.candidates, "forecast", forecast)
    monkeypatch.setattr(run.parent, "forecast", forecast)
    monkeypatch.setattr(
        run.parent,
        "validation_observations",
        lambda: {
            k: {"time": v.time, "targets": v.targets} for k, v in read("val").items()
        },
    )
    return plan, history


def test_no_validation_before_choices_and_no_unprotected_edit(tmp_path, monkeypatch):
    plan, history = _synthetic(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        run.forecast(tmp_path, plan)
    choice = run.freeze(tmp_path, plan)
    assert history == ["train"]
    assert choice["selected"] == "extra"
    assert choice["policies"]["inherited"]["selected"] == run.PARENT
    with pytest.raises(FileNotFoundError):
        run.assess(tmp_path, plan)
    assert history == ["train"]
    predictions = run.forecast(tmp_path, plan)
    assert set(predictions["events"]["val_000"]["predictions"]) == {run.PARENT, "extra"}
    result = run.assess(tmp_path, plan)
    assert result["qualification"]["qualified"]
    assert not result["policies"]["inherited"]["qualified"]
    assert run.freeze(tmp_path, plan) == choice
    assert run.forecast(tmp_path, plan) == predictions
    assert run.assess(tmp_path, plan) == result


@pytest.mark.parametrize("constant,break_refit", [(True, False), (False, True)])
def test_abstention_and_refit_guard(tmp_path, monkeypatch, constant, break_refit):
    plan, history = _synthetic(
        tmp_path, monkeypatch, constant=constant, break_refit=break_refit
    )
    d = run.freeze(tmp_path, plan)
    assert d["selected"] == run.PARENT
    assert history == ["train"]
    if constant:
        assert d["nomination"]["advanced"] == []
        assert d["diagnosis"]["target"] is None
    else:
        assert d["confirmation"]["selected"] == "extra"
        assert not d["deployment"]["guard"]["eligible"]


def test_failed_event_cannot_disappear_from_qualification():
    p = {
        "val_0": {"scores": {"m": {"error": "invalid forecast"}}},
        "val_1": {"scores": {"m": {"nmse": 0.01, "joint_pass": True}}},
    }
    assessment = run.qualify(p, "m", 0.1)
    assert assessment["events"] == 2 and assessment["scored"] == 1
    assert not assessment["passed"] and assessment["mean_nmse"] is None
