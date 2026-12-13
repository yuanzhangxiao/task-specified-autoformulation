"""Exercise the retrospective no-transfer control without saved experiment files."""

from copy import deepcopy

import pytest

from scripts import diagnose_basin_difficulty as diagnostic


def test_local_upper_bound_uses_linear_forcing_and_excludes_initial_point():
    row = {
        "trajectory_id": "train_000",
        "time": [0, 2, 3],
        "inputs": {"inflow_down": [0, 2, 2], "inflow_up": [999] * 3},
        "covariates": {"area_down": 2},
        "targets": {"h_down": [4, 4.5, 8]},
    }
    result = diagnostic.local_bound([row], 2.0)
    assert result["curves"][0]["ceiling_m"] == [4, 5, 6]
    assert result["exceedances"] == 1
    assert result["points"] == 2
    assert result["lower_bound"]["nmse"] == 0.5
    assert result["lower_bound"]["rmse_mm"] == pytest.approx(1000 * 2**0.5)


@pytest.mark.parametrize("name", ["inflow_up", "inflow_down", "h_down"])
def test_matching_rejects_changed_forcing_or_start(monkeypatch, name):
    events = diagnostic.base.events

    def altered(packet, split):
        rows = events(packet, split)
        if packet == diagnostic._packet("coupled", "noise0"):
            group = "inputs" if name.startswith("inflow") else "targets"
            rows[0][group][name][0] += 1
        return rows

    monkeypatch.setattr(diagnostic.base, "events", altered)
    with pytest.raises(ValueError, match="schedules"):
        diagnostic._matched("train")


def _reference(path):
    """Use synthetic perfect curves as a stand-in for the archived forecaster."""
    tasks = {}
    for group, by_noise in diagnostic._matched("val").items():
        for noise, rows in by_noise.items():
            key = diagnostic._packet(group, noise).name
            if key == diagnostic.base.TASKS["basin"]:
                key = "basin"
            curves = [
                {
                    "trajectory_id": r["trajectory_id"],
                    "time": r["time"],
                    "observed": r["targets"],
                    "predicted": deepcopy(r["targets"]),
                }
                for r in rows
            ]
            tasks[key] = {
                "verified": True,
                "validation": diagnostic.content_hash(rows),
                "leader": "fixture",
                "result": {"curves": curves, "nmse": 0, "reasons": []},
            }
    diagnostic.sealed_write(path, {"tasks": tasks})


def test_freeze_before_scoring_and_deterministic_resume(tmp_path, monkeypatch):
    reference = tmp_path / "archive.json"
    _reference(reference)
    root = tmp_path / "control"
    events = diagnostic.base.events

    def guarded(packet, split):
        assert split == "train" or (split == "val" and (root / "frozen.json").is_file())
        return events(packet, split)

    monkeypatch.setattr(diagnostic.base, "events", guarded)
    result = diagnostic.run(root, reference)
    frozen = diagnostic.sealed_read(root / "frozen.json")
    assert result["frozen"] == frozen["artifact_sha256"]
    coupled = result["conditions"]["coupled"]
    assert coupled["noise0"]["reference"]["nmse"] == 0
    bound = coupled["clean_local_bound"]
    for split in ("train", "val"):
        assert bound[split]["exceedances"] > 0
        local = result["conditions"]["independent"]["clean_local_bound"][split]
        assert local["exceedances"] == 0
    for noise in diagnostic.NOISES:
        choice = frozen["choices"][noise]
        fits = list(choice["fits"].values())
        assert len(fits) == 6
        assert all(
            "inflow_up" not in f["spec"]["graph"]["sources"]["h_down"] for f in fits
        )
        control = coupled[noise]["misspecified_control"]
        assert control["training_nmse"] == min(f["training_nmse"] for f in fits)
        assert choice["below_training_limit"] == 0
    clean = coupled["noise0"]["misspecified_control"]
    assert clean["training_nmse"] >= bound["train"]["lower_bound"]["nmse"]
    assert clean["nmse"] >= bound["val"]["lower_bound"]["nmse"]

    def no_refit(*args, **kwargs):
        pytest.fail("Repeated a cached fit")

    monkeypatch.setattr(diagnostic.base, "fit_formula", no_refit)
    assert diagnostic.run(root, reference) == result
    monkeypatch.setattr(
        diagnostic.base, "BUDGET", diagnostic.base.BUDGET | {"seed": 101}
    )
    with pytest.raises(ValueError, match="identity changed"):
        diagnostic.run(root, reference)
