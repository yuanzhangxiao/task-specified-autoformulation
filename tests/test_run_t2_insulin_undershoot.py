"""Training-only enrollment and matched fitting for the insulin undershoot trial."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_t2_insulin_undershoot as trial


def _public_events():
    t = np.arange(81.0)
    records = {}
    for i in range(16):
        key = f"train_{i:03d}"
        y = np.full_like(t, 20.0)
        if i == 1:
            y[35] = 18.0
        meal = (t == 4).astype(float) if i not in (0, 11, 12, 13, 14) else t * 0
        records[key] = {
            "trajectory_id": key,
            "time": t,
            "auxiliaries": {},
            "inputs": {
                trial.basal.original.MEAL: meal,
                trial.basal.original.INFUSION: t * 0,
            },
            "targets": {"Gp": t + 1, "U": t + 1, "I": y + (t / 1000 if i == 2 else 0)},
        }
    return records


def test_floor_witness_uses_initial_and_ignores_exact_tolerance():
    rows = _public_events()
    fitting = [rows["train_000"], rows["train_001"]]
    assert not trial.diagnose(fitting, 2)["triggered"]
    out = trial.diagnose(fitting, 1)
    assert out["affected"] == ["train_001"]
    assert out["witnesses"]["train_001"]["time_min"] == 35
    assert out["basal_calibration"]["event_means"] == {"train_000": 20.0}
    with pytest.raises(ValueError, match="training"):
        trial.diagnose([fitting[0] | {"trajectory_id": "val_000"}], 1)
    with pytest.raises(ValueError, match="tolerance"):
        trial.diagnose(fitting, -1)


def test_panel_specific_enrollment_resume_and_forecast_scope(tmp_path):
    rows = _public_events()
    calls = []

    def fit(fit_rows, family, start, budget):
        calls.append((family, start, budget, [r["trajectory_id"] for r in fit_rows]))
        return {"family": family, "qualified": True, "start": start, "nfev": budget}

    def predict(endpoint, row):
        assert set(row["targets"]) == {"I", "Gp"}
        assert all(len(y) == 1 for y in row["targets"].values())
        return {
            k: np.full(len(row["time"]), row["targets"]["I"][0])
            for k in ("I", "Gp", "U")
        }

    config = json.loads(trial.CONFIG.read_text())
    engine = SimpleNamespace(
        __file__=__file__, fit=fit, predict=predict, equations=lambda f: f
    )
    choices = trial.select(tmp_path, config, rows, engine)
    assert len(calls) == 9
    assert {x[2] for x in calls} == {1200}
    ab = sealed_read(tmp_path / "triggers/AB.json")
    cd = sealed_read(tmp_path / "triggers/CD.json")
    assert ab["affected"] == ["train_001"]
    assert cd["affected"] == []
    for ep in choices["episodes"]:
        assert not set(ep["fit_ids"]) & set(ep["selection_ids"] + ep["assessment_ids"])
        assert (ep["arms"]["revised"]["fit"] is not None) == (ep["panel"] == "AB")
    deployment = trial.export(tmp_path, config, rows, engine)
    assert set(deployment["models"]) == {"parent", "revised"}
    assert len(calls) == 15
    summary = trial.assess(tmp_path, config, rows, engine)
    assert summary["arms"]["revised"]["assessment_qualified"] == 8
    assert summary["arms"]["parent"]["assessment_qualified"] == 16
    assert set(summary["arms"]["revised"]["failures"].values()) == {
        "no fitting witness"
    }
    assert trial.select(tmp_path, config, rows, engine) == choices
    assert trial.export(tmp_path, config, rows, engine) == deployment
    assert trial.assess(tmp_path, config, rows, engine) == summary
    assert len(calls) == 15
    with pytest.raises(ValueError, match="frozen artifact differs"):
        trial.prepare(
            tmp_path, config | {"trigger_tolerance_pmol_L": 3.0}, rows, engine
        )
