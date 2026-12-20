"""Check fixed-family manifest and stage ordering on anonymous synthetic records."""

from types import SimpleNamespace

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.orion_continuation import fit, panel


def sample():
    return {
        "time": [0, 1, 2, 3, 4],
        "inputs": {"voltage": [1, 2, 3, 2, 1]},
        "auxiliaries": {},
        "covariates": {},
        "targets": {"displacement": [0, 2, 4, 2, 0]},
        "trajectory_id": "train_000",
    }


def test_curve_seal_and_grid(tmp_path, monkeypatch):
    row = sample()
    a = SimpleNamespace(root=tmp_path)
    arms = fit.POLICY["controls"]
    record = {
        "family": "v4",
        "original": {"target": "displacement", "scales": {"output": 2.0}},
        "slots": dict.fromkeys(arms, None),
    }

    def fake(model, req, family):
        assert "targets" not in req
        return {"displacement": [0, 2, 4, 2, 4]}

    monkeypatch.setattr(panel.release, "packet", lambda p: ("", [row]))
    monkeypatch.setattr(panel, "issue", fake)
    monkeypatch.setattr(panel.replay, "loop", lambda m, r, **kw: fake(m, r, "v4"))
    roster = [("event", "task/fold", "id", None, {"omit": ["train_000"]})]
    args = (a, "seal", roster, {"id": record})
    with pytest.raises(FileNotFoundError):
        panel.freeze(*args, False)
    frozen = panel.freeze(*args, True)
    assert panel.freeze(*args, False) == frozen
    item = frozen["curves"]["event"]["task/fold"]["train_000"]
    raw = fake(None, inputs(row), "v4")
    checked = panel._check(record, item, row, raw)
    assert checked["nmse"] == dict.fromkeys(arms, 1.0)
    assert not any(checked["replay_sd"].values())
    with pytest.raises(ValueError, match="Prior"):
        panel._check(record, item, row, None)
    with pytest.raises(ValueError, match="Prior"):
        panel._check(record, item, row, row["targets"])
    row["inputs"]["voltage"][1] = 9
    with pytest.raises(ValueError, match="parent"):
        panel.freeze(*args, False)


def test_missing_predictions_stay_visible():
    scored = {"nmse": {"original": 0.3, "polish": None, "expanded": 0.1}}
    result = panel.stats({"a": scored, "b": scored})
    assert result["polish"]["coverage"] == 0 and result["polish"]["mean"] is None
    assert result["original"]["mean"] == 0.3 and result["expanded"]["mean"] == 0.1


def test_required_restart_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(panel.cold, "check_plan", lambda *args: "pin")
    monkeypatch.setattr(panel.fit, "identity", lambda: {})
    original = {
        "training_nmse": 0.1,
        "optimizer": {
            "selection": {
                "nmse": 0.1,
                "risk": 0.1,
                "plateau_penalty": 0,
                "command_change": 0,
            }
        },
    }
    task = {"parent": original, "family": "v3", "starts": [{}] * 3, "rows": [sample()]}
    trials = []
    receipts = []
    for i in range(4):
        key = f"slot-{i}"
        t = {"slot": key, "failure": "no eligible iterate"}
        r = sealed_write(
            tmp_path / f"{key}.json", {"plan": content_hash(["pin", key]), "value": t}
        )
        trials.append(t)
        receipts.append(r["artifact_sha256"])
    data = {
        "plan": "pin",
        "training": content_hash(task["rows"]),
        "original": original,
        "family": "v3",
        "trials": trials,
        "receipts": receipts,
        **fit.select(original, trials),
    }
    receipt = sealed_write(tmp_path / "decision.json", data)["artifact_sha256"]
    assert panel.verify(tmp_path, task, receipt)["slots"]["expanded"] is None
    (tmp_path / "slot-1.json").write_bytes((tmp_path / "slot-2.json").read_bytes())
    with pytest.raises(ValueError, match="restart"):
        panel.verify(tmp_path, task, receipt)
