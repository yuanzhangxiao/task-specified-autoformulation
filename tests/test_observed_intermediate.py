"""Only grant input use to a forecast that can generate the intermediate."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import observed_intermediate as bridge
from autoformalism.research import trajectory_function_fitting as solver
from scripts import run_common_construction as run


def _data():
    """Unrelated synthetic signals with a separate observed state and feedback."""
    from scipy.signal import lsim

    rows = []
    time = np.linspace(0, 4, 81)
    for i, amplitude in enumerate((0, 1, -1, 2)):
        u = 3 + amplitude * np.sin(time * (i + 1))
        _, output, _ = lsim(
            (
                np.array([[-1.0, 1.0], [0.3, -2.3]]),
                np.array([[0.0], [2.0]]),
                np.eye(2),
                np.zeros((2, 1)),
            ),
            u,
            time,
            X0=[3, 3],
        )
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": time.tolist(),
                "inputs": {"forcing": u.tolist()},
                "covariates": {},
                "auxiliaries": {"temp": output[:, 1].tolist()},
                "targets": {"temperature": output[:, 0].tolist()},
            }
        )
    return rows


def _spec():
    return {
        "graph": {
            "variable_types": {"temperature": "differential"},
            "sources": {"temperature": ["temp", "temperature"]},
            "initializers": {
                "temperature": {"mode": "observed_initial", "channel": "temperature"}
            },
        },
        "formula": {
            "parameters": {"proxy": 1.0},
            "initializers": {},
            "equations": {"temperature": "proxy*(temp-temperature)"},
        },
        "family": "synthetic",
        "evidence": {},
    }


def test_measured_history_removed_feedback_and_closure():
    rows = _data()
    spec = _spec()
    original = deepcopy(spec)
    projection = bridge._projection(rows, "forcing", "temp", "temperature", True)
    assert projection["coefficients"] == pytest.approx([2, 0.3], abs=0.01)
    assert projection["increment_mse"] < projection["without_driver_mse"]
    info = projection | {
        "driver": "forcing",
        "observed": "temp",
        "feedback": "temperature",
        "scale": 0.3,
        "differences": True,
    }
    child = bridge._substitute(spec, info, {"temperature", "temp", "forcing"})
    assert original == spec
    z = child["revision"]["state"]
    assert child["formula"]["equations"]["temperature"] == f"proxy*({z}-temperature)"
    engine = solver._Rollout(child["graph"], child["formula"], ["temperature", z], 4)
    assert engine.forcings == ["forcing"]
    assert set(engine.readings) == {"temp", "temperature"}
    params = [child["formula"]["parameters"][p] for p in engine.parameters]
    truth = bridge.auxiliary_replay(child, child["formula"], rows, "train")
    assert truth["nmse"] < 0.001
    corrupted = deepcopy(rows)
    for row in corrupted:
        for key in ("auxiliaries", "targets"):
            for v in row[key].values():
                v[1:] = [1000.0] * len(v[1:])

    def predict(data):
        return engine.run(
            [engine.record(r) for r in solver._rows(data, "train")], params
        )

    for (y, _), (other, _) in zip(predict(rows), predict(corrupted), strict=True):
        np.testing.assert_array_equal(y, other)
    assert (
        bridge.auxiliary_replay(child, child["formula"], corrupted, "train")["nmse"] > 1
    )
    with pytest.raises(ValueError, match="development"):
        bridge.auxiliary_replay(child, {}, rows, "test")
    alias = deepcopy(child)
    alias["graph"]["sources"][z].append("temp")
    with pytest.raises(ValueError, match="history remains"):
        bridge.auxiliary_replay(alias, {}, rows, "train")


def test_no_automatic_credit_for_unassigned_or_undetermined_effect():
    rows = _data()
    assert bridge.alternatives(_spec(), {}, rows, {}, {"status": "proposed"}, {}) == {}
    one = rows[:2]
    assert "reason" in bridge._projection(one, "forcing", "temp", "temperature", True)
    with pytest.raises(ValueError, match="train"):
        bridge.alternatives({}, {}, [rows[0] | {"trajectory_id": "val_0"}], {}, {}, {})


def test_suite_enumerates_even_unsupported_prompts(tmp_path, monkeypatch):
    folder = tmp_path / "phase_c_hold"
    folder.mkdir()
    (folder / "proposer_prompt.txt").write_text("unknown mechanism")
    monkeypatch.setattr(run.base, "PUBLIC", tmp_path)

    def events(path, split):
        assert path == folder and split == "train"
        return _data()

    monkeypatch.setattr(run.base, "events", events)
    plan, data = run.inputs(suite=True)
    assert not data and set(plan["abstentions"]) == {"phase_c_hold"}
    out = tmp_path / "run"
    first = run.run(out, suite=True)
    assert first == run.run(out, suite=True)
    assert not first["leaders"]["24"]
    (folder / "proposer_prompt.txt").write_text("changed")
    with pytest.raises(ValueError, match="inputs or policy"):
        run.run(out, suite=True)


def test_observed_intermediate_after_lock_with_renamed_columns(tmp_path, monkeypatch):
    """Exercise the whole graph rewrite with no canonical task or channel names."""
    from scripts import score_input_routes

    packet = run.base.PUBLIC / run.base.TASKS["cstr-easy"]
    text = (packet / "proposer_prompt.txt").read_text()
    original = run.base.events
    calls = []
    labels = {
        "T": "reading",
        "C": "sample",
        "Tf": "forceA",
        "Tjf": "forceB",
        "Cf": "forceC",
        "Tj": "probe",
    }
    for old, new in labels.items():
        text = text.replace(f"{old}(t)", f"{new}(t)")
    directory = tmp_path / "phase_c_trial"
    directory.mkdir()
    (directory / "proposer_prompt.txt").write_text(text)
    root = tmp_path / "results"

    def data(path, split):
        assert path == directory
        assert split == "train" or (
            split == "val"
            and (root / "frozen.json").is_file()
            and (root / "training_models.json").is_file()
        )
        calls.append(split)
        rows = original(packet, split)
        for r in rows:
            for role in ("inputs", "targets", "auxiliaries"):
                r[role] = {labels[n]: v for n, v in r[role].items()}
        return rows

    def reviewed(*args):
        assert (root / "frozen.json").is_file()
        calls.append("review")
        return {
            "status": "unavailable",
            "reasons": [],
            "limitations": ["synthetic names"],
        }

    monkeypatch.setattr(run.base, "PUBLIC", tmp_path)
    monkeypatch.setattr(run.base, "events", data)
    monkeypatch.setattr(run, "LIMITS", (1,))
    monkeypatch.setattr(score_input_routes.review, "audit", reviewed)
    with pytest.raises(FileNotFoundError):
        score_input_routes.score(root)
    decision = run.run(root, suite=True)
    assert calls == ["train"]
    assert decision["without_intermediate"]["phase_c_trial"] is None
    name = decision["leaders"]["1"]["phase_c_trial"]
    assert name
    _, records, _, _ = run.verified(root, suite=True)
    item = records[name]
    trial = item["attempts"][item["choice"]]
    info = trial["spec"]["revision"]
    assert (
        info["observed"] == "probe"
        and info["driver"] == "forceB"
        and info["feedback"] == "reading"
    )
    assert info["differences"] and not trial["audit"]["reasons"]
    assert all(
        x["audit"]["reasons"]
        for x in item["attempts"].values()
        if x["proposal"]["observed"] == "sample"
    )
    batch = score_input_routes.score(root)
    assert calls[-2:] == ["val", "review"]
    assert batch["models"][name]["history_erased_identical"]
    assert batch["cases"]["phase_c_trial"]["reviewed_and_replayed"] == 0
    assert batch == score_input_routes.score(root)
