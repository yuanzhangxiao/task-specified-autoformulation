"""Verify scientific transcription, training/validation separation and resume."""

import json

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import fit_cstr_20b_forecasts as trial


def test_seed_plan_keeps_conflicts_and_duplicate_forms():
    assert trial.ARMS["linear_positive"]["seeds"] == ["101", "103"]
    assert trial.ARMS["linear_signed"]["seeds"] == ["104"]
    assert {k for k, v in trial.ARMS.items() if "100" in v["seeds"]} == {
        "arrhenius_positive",
        "arrhenius_negative",
    }
    assert {k for k, v in trial.ARMS.items() if "102" in v["seeds"]} == {
        "initial_arrhenius_positive",
        "arrhenius_positive",
    }


def test_transcription_rejects_a_substituted_equation(tmp_path, monkeypatch):
    model = {"rhs": "a * C"}
    request = {"seed": 101}
    hash_ = trial.proposals.digest
    monkeypatch.setattr(trial, "REPLY_HASHES", {"seed-101": hash_(model)})
    monkeypatch.setattr(
        trial.proposals.worker,
        "load_manifest",
        lambda _: {"sha256": "test_hash", "requests": {"seed-101": request}},
    )
    folder = tmp_path / "generate-responses"
    folder.mkdir()
    path = folder / "seed-101.json"

    def receipt(value):
        reply = {"choices": [{"message": {"content": json.dumps(value)}}]}
        path.write_text(
            json.dumps(
                {
                    "response": reply,
                    "response_sha256": hash_(reply),
                    "manifest_sha256": "test_hash",
                    "request_sha256": hash_(request),
                    "status": "responded",
                }
            )
        )

    receipt(model)
    assert trial.reply_identity(tmp_path)["manifest"] == "test_hash"
    receipt({"rhs": "b * Cf"})
    with pytest.raises(ValueError, match="scientific transcription"):
        trial.reply_identity(tmp_path)


def test_frozen_before_validation_no_future_temperature_and_resume(
    tmp_path, monkeypatch
):
    source = tmp_path / "previous"
    root = tmp_path / "fits"
    source.mkdir()
    ids = ["train_000", "train_001", "train_002"]
    monkeypatch.setattr(
        trial,
        "prepare",
        lambda root, *a: sealed_write(
            root / "plan.json",
            {
                "split": {"refit": ids[:2], "confirmation": [ids[2]], "all": ids},
                "arms": {"linear_positive": {}},
                "max_nfev_per_start": 30,
            },
        ),
    )
    row = {
        "time": [0, 1, 2, 3],
        "targets": {"T": [2, 3, 2, 1]},
        "supplied": {"C": [1, 2, 1, 0]},
    }
    observed_calls = []

    def load(_, split):
        observed_calls.append(split)
        if split == "val":
            assert (root / "frozen.json").exists()
        roster = ids if split == "train" else ["val_000"]
        return {key: row | {"id": key} for key in roster}

    monkeypatch.setattr(trial.discovery, "load_rows", load)
    monkeypatch.setattr(
        trial, "ARMS", {"linear_positive": trial.ARMS["linear_positive"]}
    )
    monkeypatch.setattr(trial, "CONTROLS", {})

    def fit(variant, rows, **kw):
        assert all(r["id"].startswith("train_") for r in rows)
        return {"variant": variant, "coefficients": {"feed": 1}, "n": len(rows)}

    monkeypatch.setattr(trial.fitting, "fit", fit)

    def rollout(model, time, initial, supplied):
        assert set(supplied) == {"C"}
        return [initial] * len(time)

    monkeypatch.setattr(trial.fitting, "forecast", rollout)
    trial.run(root, comparator=source, training_only=True)
    assert observed_calls == ["train"]
    frozen = sealed_read(root / "frozen.json")
    assert frozen["models"]["linear_positive"]["n"] == 3
    assert frozen["confirmation_models"]["linear_positive"]["n"] == 2
    # Stand-in control packet without control curves.
    record = {"time": row["time"], "observed": row["targets"]["T"], "scores": {}}
    sealed_write(
        source / "evaluation.json",
        {
            "panels": {
                "validation": {"val_000": record},
                "confirmation": {"train_002": record},
            }
        },
    )
    sealed_write(source / "frozen.json", {"result": {"models": {}}})
    assert trial.run(root, comparator=source)["linear_positive"]["n"] == 1
    monkeypatch.setattr(
        trial.fitting, "forecast", lambda *a, **k: pytest.fail("duplicate rollout")
    )
    trial.run(root, comparator=source)
    assert observed_calls == ["train", "val", "val"]


def test_control_observations_cannot_be_mixed():
    archive = {"panels": {"validation": {"val_000": {"time": [0], "observed": [0]}}}}
    with pytest.raises(ValueError, match="observations differ"):
        trial.add_controls(
            {"validation": {"val_000": {"time": [0], "observed": [1]}}},
            archive,
            {"validation": 1},
        )
