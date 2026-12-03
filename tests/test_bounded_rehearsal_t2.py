"""Exercise fitted T2 forecasts and split boundaries before any validation access."""

import json

import numpy as np
import pytest

from scripts import bounded_rehearsal_t2 as trial


def test_plan_stays_on_training_and_excludes_discovery_from_portfolio(monkeypatch):
    reads = []
    original = trial._rows

    def log_read(split):
        reads.append(split)
        return original(split)

    monkeypatch.setattr(trial, "_rows", log_read)
    plan = trial.plan()
    assert reads == ["train"]
    assert set(plan["discovery"]).isdisjoint(plan["selection_ids"])
    assert len(plan["selection_ids"]) == 8
    omitted = []
    for split in plan["folds"].values():
        assert len(split["fit"]) == 12
        assert set(split["fit"]).isdisjoint(split["assess"])
        omitted.extend(split["assess"])
    assert sorted(omitted) == plan["all_train_ids"]
    with pytest.raises(ValueError):
        trial._rows("test")


def test_native_forecast_and_score_are_causal_on_training_only(monkeypatch):
    monkeypatch.setattr(trial, "BUDGET", 2)
    plan = trial.plan()
    rows = trial._rows("train")
    ids = plan["discovery"]
    parent = trial._parent([rows[i] for i in ids])
    row = rows[plan["selection_ids"][0]]
    inputs = trial.splits.seq.forecast_inputs(row)
    with pytest.raises(ValueError, match="target inputs"):
        trial.forecast(parent, row)
    base = trial.forecast(parent, inputs)
    json.dumps(trial.score(parent, row, base), allow_nan=False)
    arm = "gate:meal:glucose"
    endpoint = trial.revision.fit(
        parent, [rows[i] for i in ids], trial._start(parent, arm), budget=2
    )
    assert endpoint["fit_ids"] == ids and endpoint["nfev"] == 2
    child = trial.forecast(endpoint | {"strength": 0}, inputs)
    for target in base:
        np.testing.assert_allclose(child[target], base[target], atol=1e-8)


def test_individual_invalid_arm_keeps_control_and_resume(tmp_path, monkeypatch):
    ids = [f"train_{i:03d}" for i in range(16)]
    data = {
        i: {
            "trajectory_id": i,
            "time": [0, 1],
            "targets": {k: [0, 1] for k in trial.ode.TARGETS},
            "inputs": {},
            "auxiliaries": {},
        }
        for i in ids
    }
    monkeypatch.setattr(trial, "_rows", lambda _: data)
    plan = {
        "discovery": ids[:8],
        "folds": {"a": {"fit": ids[:8], "assess": ids[8:]}},
        "selection_ids": ids[8:],
        "all_train_ids": ids,
    }
    child = "gate:meal:glucose"
    base = {"nfev": 3, "reference": {"substeps": 2}, "parameters": {"i_meal": 1}}
    monkeypatch.setattr(trial, "_parent", lambda _: base)
    monkeypatch.setattr(
        trial.revision,
        "propose",
        lambda *_: {"generated": [child], "screen_evaluations": 1},
    )
    monkeypatch.setattr(
        trial.allocation, "allocate", lambda *_, **kw: {"selected": [child]}
    )

    def fit(parent, rows, arm, **kw):
        if arm["id"] == child:
            raise ValueError("rejected child")
        return parent | {"strength": 0}

    monkeypatch.setattr(trial.revision, "fit", fit)
    monkeypatch.setattr(
        trial.revision,
        "predict",
        lambda *_, **kw: {k: np.zeros(2) for k in trial.ode.TARGETS},
    )
    monkeypatch.setattr(
        trial,
        "score",
        lambda *_: {
            "nmse": 1.0,
            "target_nmse": dict.fromkeys(trial.ode.TARGETS, 1.0),
            "features": {},
        },
    )
    first = trial.train(tmp_path, plan)
    assert first["candidates"]["linear"]["valid"]
    assert first["candidates"][child]["valid"] is False
    assert len(first["hard_failures"][child]) == 2
    monkeypatch.setattr(
        trial.revision, "fit", lambda *_, **kw: pytest.fail("repeated fit")
    )
    assert first == trial.train(tmp_path, plan)
