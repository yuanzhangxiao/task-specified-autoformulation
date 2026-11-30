"""Check training-only deployment selection and replay without assessment receipts."""

from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import export_t2_meal_revision_candidate as deploy


def _choice(names):
    episodes = []
    for name, model in zip(("AB-C", "AB-D", "CD-A", "CD-B"), names, strict=True):
        key = model + "-start0"
        episodes.append(
            {
                "episode": name,
                "arms": {
                    "revision": {
                        "fit": key,
                        "candidates": {key: {"score": 0.5}},
                    }
                },
            }
        )
    return {"episodes": episodes}


def test_plurality_and_lexical_ties():
    families = ("recovery", "delay")
    rule = _choice(["recovery", "delay", "recovery", "delay"])
    assert deploy.plurality(rule, families)[0] == "delay"
    rule["episodes"][-1]["episode"] = "CD-A"
    with pytest.raises(ValueError, match="distinct"):
        deploy.plurality(rule, families)
    assert "N" in deploy.equations("delay2")["initials"]
    assert "i_glucose" in deploy.equations("recovery")["differential"]["I"]


def test_export_without_assessment_and_cache(tmp_path):
    p = deploy.Path(__file__)
    t = np.arange(80)
    rows = {}
    for i in range(16):
        key = f"train_{i:03d}"
        rows[key] = {
            "time": t,
            "trajectory_id": key,
            "inputs": {"meal_rate_g_per_min": t == 3},
            "targets": dict.fromkeys(deploy.metrics.TARGETS, i + 5 + t * 0.2),
        }
    plan = sealed_write(
        tmp_path / "plan.json",
        {
            "code": {p.name: deploy.experiment._hash(p)},
            "training_sha256": content_sha256(rows),
        },
    )
    selection = _choice(["recovery", "recovery", "recovery", "delay"])
    sealed_write(
        tmp_path / "choices.json", {**selection, "plan_sha256": plan["artifact_sha256"]}
    )
    calls = []

    def fit(items, family, start, budget):
        calls.append((len(items), family, start, budget))
        return {"family": family, "qualified": True, "nfev": 1}

    def predict(endpoint, row):
        assert all(len(v) == 1 for v in row["targets"].values())
        return {k: v[0] + t * 0.2 for k, v in row["targets"].items()}

    engine = SimpleNamespace(
        __file__=str(p), FAMILIES=("delay", "recovery"), fit=fit, predict=predict
    )
    model = deploy.export(tmp_path, rows, engine)
    assert model == deploy.export(tmp_path, rows, engine)
    assert calls == [(16, "recovery", 0, 1200)]
    assert model["endpoint"]["family"] == "recovery"
    assert not (tmp_path / "summary.json").exists()
    rows.pop("train_002")
    with pytest.raises(ValueError, match="sixteen"):
        deploy.export(tmp_path, rows, engine)
