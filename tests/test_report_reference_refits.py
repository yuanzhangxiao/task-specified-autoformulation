"""The reference comparison retains all fits and only public validation events."""

from base64 import b64decode
from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_reference_refits import ARMS, TASKS, _events, render


def _summary():
    rows = []
    for _, models, targets in TASKS:
        for model in models:
            for arm in ARMS:
                y = {key: [1.0, 1.2, 1.1] for key in targets}
                rows.append(
                    {
                        "model": model,
                        "arm": arm,
                        "reference_nmse": 0.1,
                        "training_nmse": 0.09,
                        "validation_nmse": 0.11 if arm == "constrained" else 0.12,
                        "status": "scored",
                        "parameters": 5,
                        "evaluations": 12,
                        "curves": [
                            {
                                "trajectory_id": "val_000",
                                "time": [0.0, 1.0, 3.0],
                                "observed": y,
                                "predicted": deepcopy(y),
                            }
                        ],
                        "features": {"rmse": dict.fromkeys(targets, 0.0)},
                    }
                )
    rows[0]["features"].update(
        peak_mae_minutes=12.34,
        suppression_gain=0.0,
        training_dips_captured=0,
        training_dips_observed=9,
        validation_dips_captured=0,
        validation_dips_observed=1,
        local_direction_status="unresolved",
    )
    return {"rows": rows, "test_data_opened": False}


def test_report_shows_both_fitters_and_keeps_failures(tmp_path):
    summary = _summary()
    summary["rows"][-2].update(
        status="failed <fit>",
        training_nmse=None,
        validation_nmse=None,
        curves=[],
        features={},
    )
    sealed_write(tmp_path / "summary.json", summary)
    page = render(tmp_path).read_text()
    assert "5 of 12 fits" in page
    assert "failed &lt;fit&gt;" in page
    assert "0/9" in page and "12.34" in page and "unresolved" in page
    pictures = page.split("data:image/png;base64,")[1:]
    assert len(pictures) == 6
    for img in pictures:
        assert b64decode(img.split('"', 1)[0], validate=True).startswith(b"\x89PNG")


@pytest.mark.parametrize("issue", ["event", "length", "observation", "grid"])
def test_report_rejects_incompatible_overlays(issue):
    rows = _summary()["rows"][:2]
    event = rows[1]["curves"][0]
    if issue == "event":
        event["trajectory_id"] = "train_000"
    elif issue == "length":
        event["predicted"]["I"].pop()
    elif issue == "observation":
        event["observed"]["I"][1] = 10.0
    else:
        event["time"][-1] = 0.0
    with pytest.raises(ValueError):
        _events(rows, ("Gp", "I", "U"))


def test_unsealed_summary_and_missing_arm_are_rejected(tmp_path):
    summary = _summary()
    summary["rows"].pop()
    path = tmp_path / "summary.json"
    sealed_write(path, summary)
    with pytest.raises(ValueError, match="one record"):
        render(tmp_path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        render(tmp_path)


def test_followup_must_belong_to_primary_experiment(tmp_path):
    from scripts.report_reference_refits import _loss_report

    folder = tmp_path / "objectives"
    locked = sealed_write(folder / "frozen.json", {})
    sealed_write(
        folder / "summary.json",
        {"parent": "another", "frozen": locked["artifact_sha256"]},
    )
    with pytest.raises(ValueError, match="Different fitting"):
        _loss_report(tmp_path, {"frozen": "original"})
