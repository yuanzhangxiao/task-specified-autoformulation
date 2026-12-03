"""Exercise independent latent model selection and the forecast data boundary."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_public_latent_discovery as trial


def test_discovery_ranking_prefers_matching_shapes_then_error():
    def row(passes, nmse, drivers):
        return {
            "drivers": drivers,
            "discovery": {"joint_passes": passes, "mean_nmse": nmse},
        }

    assert trial.rank(row(3, 0.5, [])) < trial.rank(row(2, 0.01, ["u"]))
    assert trial.rank(row(3, 0.01, [])) < trial.rank(row(3, 0.01, ["u"]))


def test_frozen_model_and_forecast_survive_resume(tmp_path, monkeypatch):
    original = trial.scalar.load_rows
    reads = []

    def read(packet, split):
        reads.append(split)
        if split == "train":
            return original(packet, split)
        assert split == "val" and (tmp_path / "frozen.json").is_file()
        return {"val_000": original(packet, "train")["train_015"]}

    monkeypatch.setattr(trial.scalar, "load_rows", read)
    monkeypatch.setattr(trial, "BUDGET", {"max_nfev": 3, "starts": 1})
    monkeypatch.setattr(trial.latent, "families", lambda names: [(), (names[0],)])
    trial.run(tmp_path, trial.PUBLIC, training_only=True)
    assert "val" not in reads
    first = trial.run(tmp_path, trial.PUBLIC)
    assert first["n"] == 1
    frozen = sealed_read(tmp_path / "frozen.json")["result"]
    assert len(frozen["candidates"]) == 2
    assert frozen["confirmation"]["n"] == 4
    monkeypatch.setattr(trial.latent, "fit", lambda *a, **kw: pytest.fail("refitted"))
    assert trial.run(tmp_path, trial.PUBLIC) == first
