"""Check provenance, schedule denominators, and signed insulin comparisons."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_t2_peak_recovery_fit as report


def test_shared_fit_metrics_preserve_repeat_folds_and_undefined_checks():
    arm, signal, _ = report.ARMS[0]
    record = {"scores": {arm: {signal: {"joint": True}}}}
    unknown = {"scores": {arm: {signal: {"joint": None}}}}
    result = {
        "events": {
            "fit": {
                "first": {"train_009": record, "train_002": unknown},
                "second": {"train_009": record, "train_003": unknown},
            }
        },
        "groups": dict.fromkeys(("train_002", "train_003", "train_009"), "meal_only"),
    }
    selected = report.records(result, "fit", arm, signal, splits=True)
    all_meals = report.records(result, "fit", arm, signal, splits=False)
    assert (len(selected), len(all_meals)) == (2, 4)
    assert report.count(all_meals, "joint") == "2/2"
    assert report.format_peaks([89, 131], [306.47, 295.54]) == "89 (306.5), 131 (295.5)"
    with pytest.raises(ValueError):
        report.format_peaks([1, 2], [3])


def two_curves(root):
    t = np.arange(0, 301, 20.0)
    obs = t / 2
    y = obs + 0.1 * t
    scores, insulin = {}, {}
    for arm, signal, _ in report.ARMS:
        insulin.setdefault(arm, {})[signal] = y.tolist()
        scores.setdefault(arm, {})[signal] = {
            "peaks": [],
            "peak_heights": [],
            "late_change_error": 6.0,
            "end_level_error": 30.0,
            "rmse": float(np.sqrt(np.mean((y[1:] - obs[1:]) ** 2))),
        }
    rows = {}
    for event in report.EXAMPLES:
        case = {
            "time": t.tolist(),
            "observed": {"I": obs.tolist()},
            "event": event,
            "inputs": {report.MEAL: np.zeros_like(t).tolist()},
            "fold": "fold0",
            "choices": "locked",
            "insulin": insulin,
        }
        sealed_write(root / "curves" / f"{event}.json", case)
        rows[event] = {"observed": {"peaks": [], "peak_heights": []}, "scores": scores}
    return {"choices": "locked", "events": {"omitted": {"fold0": rows}}}


def test_report_checks_signed_endpoint_and_late_change_before_plotting(tmp_path):
    summary = two_curves(tmp_path)
    curves, rows = report.read_split(tmp_path, summary)
    assert [r[-2:] for r in rows if r[2] == "Targeted, autonomous"] == [
        ["+30.0", "+6.0"],
        ["+30.0", "+6.0"],
    ]
    report.plot_split_curves(curves, tmp_path / "plot.png")
    assert (tmp_path / "plot.png").read_bytes().startswith(b"\x89PNG")
    assert report.capacity_section(tmp_path, curves) == ""
    with pytest.raises(ValueError, match="locked event"):
        report.read_split(tmp_path, summary | {"choices": "other"})
    rows = summary["events"]["omitted"]["fold0"]["train_009"]["scores"]
    rows["simulated_targeted"]["simulated"]["late_change_error"] = -6.0
    with pytest.raises(AssertionError):
        report.read_split(tmp_path, summary)


def test_fold_signatures_must_agree(tmp_path):
    plan = sealed_write(tmp_path / "plan.json", {"panels": {}})["artifact_sha256"]
    choices = sealed_write(
        tmp_path / "choices.json", {"plan": plan, "decisions": {"one": "old"}}
    )["artifact_sha256"]
    sealed_write(
        tmp_path / "summary.json",
        {
            "plan": plan,
            "choices": choices,
            "official_validation_accessed": False,
            "test_accessed": False,
            "decisions": {"one": {"artifact_sha256": "different"}},
        },
    )
    with pytest.raises(ValueError, match="locked public"):
        report.verified(tmp_path)


def test_grid_verdict_summarizes_only_omitted_events_and_frozen_choices(tmp_path):
    stable = {"changed_checks": {}}
    changed = {"changed_checks": {"peak_pass": [False, True]}}
    sealed_write(
        tmp_path / "grid.json",
        {
            "test_accessed": False,
            "official_validation_accessed": False,
            "summary": "correct",
            "refinement_factor": 4,
            "selection_gates": {"fold0": {"control": stable, "targeted": stable}},
            "events": {
                "omitted": {
                    "control": {"train_001": {"simulated": changed, "measured": stable}}
                }
            },
        },
    )
    html = report.grid_section(tmp_path, {"artifact_sha256": "correct"})
    assert "0/2" in html and "1/2" in html
    with pytest.raises(ValueError, match="Finer-grid replay"):
        report.grid_section(tmp_path, {"artifact_sha256": "wrong"})


def test_near_miss_requires_both_later_peaks_and_recovery_within_tolerance():
    close = {
        "observed": [80, 120],
        "forecast": [20, 78, 118],
        "forecast_heights": [105, 295, 280],
        "observed_heights": [300, 283],
        "height_tolerance": 5,
        "lag": -11,
        "observed_lag": -12,
        "endpoint_error": 5,
        "late_change_error": -5,
    }
    assert report.matches_after_early_peak(close)
    for change in (
        {"endpoint_error": 5.01},
        {"forecast": [20, 70, 131]},
        {"forecast_heights": [105, 295, 277.9]},
        {"lag": None},
    ):
        assert not report.matches_after_early_peak(close | change)
