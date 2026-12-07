"""Exercise one release-independent entry point, the validation barrier and replay."""

import json
from pathlib import Path

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_public_freeze_rehearsal as runner


def _synthetic(split):
    rows = {}
    for i in range(8 if split == "train" else 4):
        t = np.arange(21) / 2
        u = (i + 1) * 0.5 + np.sin(t * (i + 2) / 8)
        y = 2 + i + np.r_[0, np.cumsum((u[:-1] + u[1:]) / 4)]
        k = f"{split}_{i:03}"
        rows[k] = {
            "id": k,
            "time": t.tolist(),
            "targets": {"y": y.tolist()},
            "supplied": {"u": u.tolist()},
        }
    return rows


def test_cold_rehearsal_seals_both_rosters_before_validation_and_exports(
    tmp_path, monkeypatch
):
    cfg = json.loads(runner.CONFIG.read_text())
    cfg["tasks"] = {"first": "one", "second": "two"}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    root, public = tmp_path / "run", tmp_path / "public"
    for k in cfg["tasks"].values():
        (public / k).mkdir(parents=True)
        for name in (
            "specification.json",
            "proposer_prompt.txt",
            "train.json",
            "val.json",
        ):
            (public / k / name).write_text(k)

    def contract(packet: Path):
        return {
            "benchmark_id": packet.name,
            "targets": ["y"],
            "external_inputs": ["u"],
            "auxiliaries": [],
            "requirements": [],
            "initialization_mode": "common_hidden_preparation",
            "required_paths": [],
            "target_domains": {"y": "unspecified"},
            "units": {"y": "m", "u": "s"},
        }

    def load(packet, split, contract):
        if split == "val":
            assert (root / "rosters.json").exists()
            assert all((root / k / "training.json").exists() for k in cfg["tasks"])
        else:
            assert split == "train"
        return _synthetic(split)

    monkeypatch.setattr(runner.release, "load_contract", contract)
    monkeypatch.setattr(runner.release, "load_events", load)
    first = runner.run(root, public, config, True)
    assert not (root / "summary.json").exists()
    out = runner.run(root, public, config)
    assert (
        out["rosters"] == first["artifact_sha256"] and out["tasks"]["first"]["primary"]
    )
    task = root / "first"
    f = sealed_read(task / "development.json")
    key = next(iter(_synthetic("val")))
    req = runner.release.forecast_inputs(
        _synthetic("val")[key], contract(public / "one")
    )
    assert (
        runner.predict_frozen(task / "forecast-model.json", req)
        == f["curves"][key]["predictions"][f["primary"]]
    )
    with pytest.raises(ValueError, match="Expected only"):
        runner.predict_frozen(
            task / "forecast-model.json", req | {"future_target": [9]}
        )
    monkeypatch.setattr(
        runner.generator,
        "fit_candidate",
        lambda *a, **kw: pytest.fail("fit repeated on resume"),
    )
    assert runner.run(root, public, config) == out
