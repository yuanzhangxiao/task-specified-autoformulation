"""Check peak displays, role separation, forecast plots and provenance."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_t2_conditional_insulin_fit as report


def test_full_peak_list_keeps_extras_and_separates_fitted_cohorts():
    models = {
        k: {
            s: {
                "peaks": [24, 151, 203] if s == "simulated" else [202],
                "peak_pass": False,
                "full_nmse": 0.2 if s == "simulated" else None,
                "insulin_nmse": 0.3,
            }
            for s in report.SIGNALS
        }
        for k in report.MODELS
    }
    case = {"observed": {"peaks": [151, 205]}, "scores": models}
    data = {
        "events": {"fit": {"fold0": {"train_010": case}, "fold2": {"train_010": case}}},
        "groups": {"train_010": "meal_only"},
    }
    rows = report.schedule_rows(data, "fit")
    assert [r[1] for r in rows] == ["fold0", "fold0", "fold2", "fold2"]
    assert rows[0][3:] == ["151, 205", "202", "202", "202"]
    assert rows[1][4:] == ["24, 151, 203"] * 3
    sums = report.aggregate(data, "fit", "measured", "measured")
    assert (
        sums["events"] == 2 and sums["peak_examples"] == 2 and sums["peaks_pass"] == 0
    )
    assert sums["full_nmse"] is None
    assert report.peaks_text(None) != report.peaks_text([])


def test_plot_and_projection_check(tmp_path):
    t = np.arange(5.0)
    data = {
        "time": t.tolist(),
        "inputs": {report.MEAL: [0, 1, 0, 0, 0]},
        "observed": {"I": t.tolist()},
        "insulin": {m: {s: t.tolist() for s in report.SIGNALS} for m in report.MODELS},
        "fold": "fold0",
        "choices": "locked",
    }
    scores = {m: {s: {"rmse": 0.0} for s in report.SIGNALS} for m in report.MODELS}
    result = {
        "choices": "locked",
        "events": {
            "omitted": {"fold0": {k: {"scores": scores} for k in report.EXAMPLES}}
        },
    }
    for event in report.EXAMPLES:
        sealed_write(tmp_path / "curves" / f"{event}.json", data | {"event": event})
    curves = report.read_curves(tmp_path, result)
    pic = tmp_path / "split-insulin.png"
    report.plot(curves, pic)
    assert pic.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="locked choices"):
        report.read_curves(tmp_path, result | {"choices": "changed"})
    scores["simulated"]["measured"]["rmse"] = 1.0
    with pytest.raises(AssertionError):
        report.read_curves(tmp_path, result)


def test_report_refuses_mismatched_decision_record(tmp_path):
    plan = sealed_write(tmp_path / "plan.json", {})["artifact_sha256"]
    locked = sealed_write(
        tmp_path / "choices.json", {"plan": plan, "decisions": {"a": "old"}}
    )
    sealed_write(
        tmp_path / "summary.json",
        {
            "plan": plan,
            "choices": locked["artifact_sha256"],
            "decisions": {"a": {"artifact_sha256": "changed"}},
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    with pytest.raises(ValueError, match="locked"):
        report.render(tmp_path)


def test_diagnostics_require_matching_sources_before_plot(tmp_path):
    result = {"decisions": {"fold0": {"parent": "saved"}}, "artifact_sha256": "summary"}
    sealed_write(tmp_path / "capacity.json", {"source": "other"})
    with pytest.raises(ValueError, match="two fitting schedules"):
        report.capacity_section(tmp_path, result)
    sealed_write(tmp_path / "original-restarts.json", {"source_plan": "old"})
    sealed_write(tmp_path / "restart-peaks.json", {"summary": "summary"})
    with pytest.raises(ValueError, match="Different source"):
        report.restart_section(tmp_path, {"prior_plan": "new"}, result)
