"""Check one-to-one peak alignment and the accounting for event gains and losses."""

import numpy as np
import pytest

from scripts import report_t2_meal_shape_revision as report


def test_peak_matches_maximize_count_before_minimizing_distance():
    # A nearest-only assignment of 28 to 28 loses the earlier measured peak.
    got = report.match_peaks([20, 28], [28, 37, 80])
    assert [x["error_min"] for x in got["pairs"]] == [8, 9]
    assert got["unmatched_forecast_min"] == [80]
    # When both forecasts can explain the single peak, choose the closer.
    got = report.match_peaks([20], [12, 22])
    assert [x["error_min"] for x in got["pairs"]] == [2]
    assert report.match_peaks([55], [])["unmatched_measured_min"] == [55]


def test_split_directions_use_measured_trough_time():
    t = np.arange(5)
    curves = {
        "pair": {
            "time": t,
            "observed": {"I": [0, 30, 7, 40, 5]},
            "predictions": {"selected": {"I": [0, 10, 14, 22, 6]}},
        }
    }
    m = {
        "pair": {
            "meal_count": 2,
            "prominent_peaks": {"observed": [1, 3], "forecast": [3]},
        }
    }
    value = report.split_audit(curves, "selected", m)["pair"]["troughs"][0]
    assert value["trough"] == 2
    assert value["observed_drop"] == 23
    assert value["forecast_drop"] == -4
    assert value["observed_rebound"] == 33
    assert value["forecast_rebound"] == 8


def test_event_decomposition_explains_even_a_cancelled_mean():
    def row(v):
        return {"nmse": v, "target_nmse": dict.fromkeys(report.shape.TARGETS, v)}

    first = {k: row(v) for k, v in zip("abc", (1, 2, 3), strict=True)}
    after = {k: row(v) for k, v in zip("abc", (0.5, 2.5, 3), strict=True)}
    delta = report.error_changes(first, after)
    assert delta["I"]["sum_gains"] == pytest.approx(delta["I"]["sum_losses"])
    assert delta["I"]["better"] == {"a": -0.5}
    assert delta["I"]["worse"] == {"b": 0.5}
    assert delta["I"]["tied"] == ["c"]


def test_sealed_shape_report_rescores_every_new_and_inherited_model(
    tmp_path, monkeypatch
):
    from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
    from tests.test_report_t2_meal_history_revision import toy_receipt

    folds = {
        "full": {
            "selected": "meal_feedback",
            "shape_only": "pulse_history",
            "selection_ids": report.prior.IDS,
            "assessment_ids": report.prior.IDS,
        }
    }
    summary = {"curves": {}, "folds": folds}
    for role in report.prior.ROLES:
        curves = {}
        hashes = {}
        for key in report.prior.IDS:
            c = toy_receipt(key, role)
            for name in report.COMPARISONS:
                c["predictions"].setdefault(name, c["predictions"]["selected"])
            curves[key] = c
            rec = sealed_write(tmp_path / "curves" / role / f"{key}.json", c)
            hashes[key] = rec["artifact_sha256"]
        summary["curves"][role] = hashes
        audit = report.summarize(curves, report.COMPARISONS)
        summary[role] = {k: {"metrics": v["summary"]} for k, v in audit.items()}
    sealed_write(tmp_path / "summary.json", summary)
    monkeypatch.setattr(report.prior, "_plot", lambda *a: None)
    path = report.report(tmp_path)
    audit = sealed_read(tmp_path / "shape-audit.json")
    assert set(audit["roles"]["full"]) == set(report.COMPARISONS)
    assert "previous_selected" in path.read_text()
