"""A directional profile must stay on the selected, unexcited training endpoint."""

from pathlib import Path

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import audit_t2_meal_infusion_gain as audit
from scripts import t2_meal_revision_fits as engine


def example(eid: str, pulse: bool) -> dict:
    t = np.arange(81)
    u = np.maximum(1.0 - np.abs(t - 40) / 10.0, 0.0) if pulse else 0.0 * t
    return {
        "trajectory_id": eid,
        "time": t.tolist(),
        "inputs": {engine.INFUSION: u, engine.MEAL: t * 0.0},
        "auxiliaries": {
            "Gt": t * 0.0 + 120.0,
            "EGP": t * 0.0 + 2.0,
            "Uii": t * 0.0 + 1.0,
        },
        "targets": {"Gp": t * 0.0 + 160.0, "I": t * 0.0 + 15.0, "U": t * 0.0 + 2.0},
    }


def setup_archive(root: Path, monkeypatch, wrong_fit_ids: bool = False):
    train, held = "train_003", "train_015"
    rows = {train: example(train, False), held: example(held, True)}
    monkeypatch.setattr(engine, "load_rows", lambda: rows)
    endpoint = engine.fit([rows[train]], "parent", 0, 1)
    if wrong_fit_ids:
        endpoint["fit_ids"] = [held]
    key = "parent-start0"
    path = root / "fits" / "AB" / f"{key}.json"
    receipt = sealed_write(path, {"endpoint": endpoint})
    panel = sealed_write(
        root / "panels" / "AB.json",
        {"fit_ids": [train], "fit_digests": {key: receipt["artifact_sha256"]}},
    )
    episode = {
        "panel": "AB",
        "assessment_ids": [held],
        "fit_ids": [train],
        "arms": {"revision": {"fit": key}, "no_model": {"fit": None}},
    }
    choices = sealed_write(
        root / "choices.json",
        {"episodes": [episode], "panels": {"AB": panel["artifact_sha256"]}},
    )
    sealed_write(root / "summary.json", {"choices_sha256": choices["artifact_sha256"]})
    return rows, path


def test_training_equivalent_bounds_change_infusion_forecast(tmp_path, monkeypatch):
    _, path = setup_archive(tmp_path, monkeypatch)
    digest = sealed_read(path)["artifact_sha256"]
    result = audit.audit(tmp_path)
    assert not result["affects_model_selection"] and result["optimizer_calls"] == 0
    assert set(result["arms"]) == {"revision"}
    arm = result["arms"]["revision"]
    assert arm["fit_sha256"] == digest
    low, high = arm["bounds"]
    assert low["maximum_change_on_fit"] == high["maximum_change_on_fit"] == 0.0
    assert low["gain"] < arm["fitted_gain"] < high["gain"]
    assert (
        low["insulin_peak_on_infusion"]
        < arm["fitted_peak"]
        < high["insulin_peak_on_infusion"]
    )
    assert result == audit.audit(tmp_path)
    assert sealed_read(path)["artifact_sha256"] == digest


@pytest.mark.parametrize("which", ["inactive_forecast", "active_fit"])
def test_pulse_supports_are_checked(tmp_path, monkeypatch, which):
    rows, _ = setup_archive(tmp_path, monkeypatch)
    if which == "active_fit":
        rows["train_003"]["inputs"][engine.INFUSION][2] = 0.2
    else:
        rows["train_015"]["inputs"][engine.INFUSION][:] = 0.0
    with pytest.raises(ValueError, match=r"infusion|fitting input"):
        audit.audit(tmp_path)


def test_resigned_endpoint_cannot_stand_in_for_original(tmp_path, monkeypatch):
    _, path = setup_archive(tmp_path, monkeypatch)
    replacement = sealed_read(path)["endpoint"]
    replacement["parameters"]["i_infusion"] = 5.0
    other = tmp_path / "replacement.json"
    sealed_write(other, {"endpoint": replacement})
    other.replace(path)
    with pytest.raises(ValueError):
        audit.audit(tmp_path)


def test_wrong_fit_ids_fail_even_with_valid_digest_chain(tmp_path, monkeypatch):
    setup_archive(tmp_path, monkeypatch, wrong_fit_ids=True)
    with pytest.raises(ValueError, match="Fit differs"):
        audit.audit(tmp_path)
