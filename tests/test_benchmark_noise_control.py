"""Exercise the sensor implementation through the existing assessment interface."""

import numpy as np
import pytest

from scripts import benchmark_noise_control as study
from scripts.benchmark_observations import Draw


def test_noise_design_and_public_boundary():
    first, second = study.design(1), study.design(10)
    assert first["experiment"].pop("sd") == 0.01
    assert second["experiment"].pop("sd") == 0.10
    assert first == second
    for panel in ("A", "B"):
        assert list(first["experiment"][panel.lower()]) == ["x"]
        x = study.schedules(panel)
        np.testing.assert_array_equal(x[::2, 1, :], x[1::2, 1, :])
        assert not x[::2, 0, :].any() and not x[:, 0, -1].any()
        assert np.all(np.ptp(x[1::2, 0, :], axis=1) > 0)
        for law in study.LAWS:
            truth = study.clean(panel, law)
            assert np.all(truth[:, 0] == 0)
            difference = truth[1::2] - truth[::2]
            if law == "none":
                assert not difference.any()
            elif law == "current":
                np.testing.assert_allclose(difference, x[1::2, 0, :], atol=1e-14)
            else:
                assert np.all(np.abs(difference[:, -1]) > 0)
    pulse = study.schedules("B")[:, 0, :]
    assert study.truth("none") == 0
    assert study.truth("current") == pytest.approx(
        np.sqrt(np.mean(pulse[pulse != 0] ** 2))
    )
    np.testing.assert_allclose(study.truth("weak_memory"), 0.02 * study.truth("memory"))
    with pytest.raises(ValueError, match="positive"):
        study.design(0)
    with pytest.raises(ValueError, match="panel"):
        study.schedules("test")


def test_measured_panels_enter_after_registration_and_issue(tmp_path, monkeypatch):
    stages = []
    measure, execute = study.observations, study.registered.run

    def measured(panel, draw):
        stages.append(panel)
        return measure(panel, draw)

    def executed(stage, *args, **kwargs):
        result = execute(stage, *args, **kwargs)
        stages.append(stage)
        return result

    monkeypatch.setattr(study, "observations", measured)
    monkeypatch.setattr(study.registered, "run", executed)
    draw = Draw("memory", 5678, 0, 1)
    job = (tmp_path, "plan", draw)
    data = study._case(job)
    assert stages == ["register", "A", "issue", "B", "assess"]
    assert data["depth"] == 2
    assert data["size"]["lower"] <= study.truth("memory") <= data["size"]["upper"]
    assert data["posterior"]["history"] > 0.95
    assert study.summarize([data])["by_condition"][0]["memory_detected"] == 1
    stages.clear()
    assert data == study._case(job) and not stages
    with pytest.raises(ValueError, match="differs"):
        study._case((tmp_path, "different", draw))
    receipt = next(tmp_path.glob("runs/*/assessment/assessment.json"))
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        study._case(job)


def test_exclusion_and_intervals_are_different(tmp_path):
    rows = [
        {
            "law": "current",
            "percent": 1,
            "posterior": {"effect": 1.0, "history": 0.15},
            "depth": 1,
            "size": {"lower": 0.0, "upper": None, "evidence": "unresolved"},
        }
    ]
    result = study.summarize(rows)["by_condition"][0]
    assert result["effect_detected"] == 1 and result["memory_detected"] == 0
    assert result["size_unresolved"] == 1 and result["covered"] == 1
    assert result["effect_brier"] == 0 and result["memory_brier"] == pytest.approx(
        0.15**2
    )
    rows[0]["posterior"]["effect"] = None
    with pytest.raises(ValueError, match="Missing"):
        study.summarize(rows)
    with pytest.raises(ValueError, match="Invalid repeat"):
        study.run(tmp_path, 0)
