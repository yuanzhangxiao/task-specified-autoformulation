"""Exercise the from-scratch search, validation barrier and deterministic resume."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_public_cstr_discovery as trial


def test_whole_event_discovery_is_sealed_before_validation(tmp_path, monkeypatch):
    calls = []
    real_load = trial.load_rows

    def read(packet, split):
        if split == "val":
            assert (tmp_path / "frozen.json").exists()
        calls.append(split)
        if split == "val":
            training = real_load(packet, "train")
            return {
                i.replace("train_", "val_"): row
                for i, row in training.items()
                if i.endswith(("003", "007", "011", "015"))
            }
        return real_load(packet, split)

    monkeypatch.setattr(trial, "load_rows", read)
    start = trial.run(tmp_path, trial.PUBLIC, training_only=True)
    assert calls == ["train"]
    result = trial.run(tmp_path, trial.PUBLIC)
    assert calls == ["train", "train", "val"]
    frozen = sealed_read(tmp_path / "frozen.json")["result"]
    assert frozen["diagnosis"]["status"] == "no_repeated_failure"
    assert start["models"]["levels_and_changes"] == start["models"]["parent"]
    assert result["full_grammar_start"]["confirmation"]["passed"]
    assert result["full_grammar_start"]["validation"]["mean_nmse"] < 1e-6
    assert result["parent"]["confirmation"]["passed"]
    monkeypatch.setattr(
        trial.equations, "search", lambda *a, **k: pytest.fail("repeated search")
    )
    assert trial.run(tmp_path, trial.PUBLIC) == result


def test_future_observations_do_not_enter_rollouts():
    row = {"time": [0, 1, 2], "targets": {"y": [7, 8, 9]}, "supplied": {"u": [0, 2, 2]}}
    model = {
        "target": "y",
        "terms": [{"kind": "level", "channels": ["u"], "coefficient": 1.0}],
    }
    expected = trial.predict({"model": model}, trial.inputs(row, "y"))
    row["targets"]["y"][1:] = [-300, 700]
    assert trial.predict({"model": model}, trial.inputs(row, "y")) == expected
    assert np.allclose(expected["predictions"]["model"], [7, 8, 10])


def test_resume_rejects_mismatched_stage_and_test_split(tmp_path):
    trial.checkpoint(tmp_path, "stage", "first", lambda: {})
    with pytest.raises(ValueError, match="Upstream"):
        trial.checkpoint(tmp_path, "stage", "second", lambda: {})
    with pytest.raises(ValueError, match="public training"):
        trial.load_rows(tmp_path, "test")


def test_partial_forecast_cannot_qualify():
    result = trial.summary({"a": {"scores": {"model": {"error": "failed"}}}}, "model")
    assert result == {"n": 1, "joint_passes": 0, "mean_nmse": None, "passed": False}


@pytest.mark.parametrize("seed", [3, 43, 101, 907])
def test_anonymous_channels_recover_the_same_family(seed):
    from scripts.audit_public_cstr_discovery import assess_balance

    target, units = trial.metadata(trial.PUBLIC)
    rows = trial.load_rows(trial.PUBLIC, "train")
    shuffle = np.random.default_rng(seed).permutation(len(units))
    labels = {k: f"x{v}" for k, v in zip(sorted(units), shuffle, strict=True)}
    originals = {v: k for k, v in labels.items()}
    fit = []
    for key in sorted(rows)[::2]:
        row = rows[key]
        fit.append(
            row
            | {
                "targets": {labels[target]: row["targets"][target]},
                "supplied": {labels[k]: v for k, v in row["supplied"].items()},
            }
        )
    result = trial.equations.search(
        fit,
        labels[target],
        {labels[k]: u for k, u in units.items()},
        allow_increments=True,
        **trial.BUDGET,
    )
    winner = result["models"][0]
    decoded = [
        t | {"channels": [originals[c] for c in t["channels"]]} for t in winner["terms"]
    ]
    verdict = assess_balance(decoded)
    assert verdict["same_linear_family"] and verdict["positive_balance_signs"]
