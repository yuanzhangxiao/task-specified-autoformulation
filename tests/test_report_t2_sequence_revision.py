"""Both final model selections must be frozen before comparing their forecasts."""

import numpy as np
import pytest

from scripts import report_t2_sequence_revision as report


def test_both_validation_pairs_sealed_before_scoring(tmp_path, monkeypatch):
    val = report.validation
    t = np.arange(81.0)
    zero = np.zeros_like(t)
    observed = 10 + zero
    observed[2:4] = [12, 8]
    labels = report.trial.base.TARGETS
    rows = {
        key: {
            "time": t,
            "inputs": {report.trial.base.MEAL: zero, report.trial.base.INFUSION: zero},
            "auxiliaries": {},
            "targets": dict.fromkeys(labels, observed),
        }
        for key in val.original.EVENTS
    }
    names = ["parent", "nmse", "ordered"]
    eps = {
        p: {"policy": p, "scales": dict.fromkeys(labels, 1.0), "basal_level": 10}
        for p in names
    }
    monkeypatch.setattr(
        report,
        "deployment",
        lambda root, prior: (
            {"artifact_sha256": "examples"},
            eps,
            {p: p + "_model" for p in names},
        ),
    )
    monkeypatch.setattr(val.original, "load_validation", lambda: rows)

    def forecast(model, row):
        assert row["targets"] == {"Gp": [10], "I": [10]}
        return dict.fromkeys(labels, zero + (10 if model["policy"] == "parent" else 9))

    monkeypatch.setattr(report.trial, "predict", forecast)
    score = val.score_pair

    def guarded(*args):
        folder = tmp_path / "official-validation"
        assert (folder / "forecast-lock.json").is_file()
        for name in ("ordered", "nmse"):
            for arm in ("parent", "revised"):
                assert (
                    len(list((folder / name / arm / "forecasts").glob("*.json"))) == 4
                )
        return score(*args)

    monkeypatch.setattr(val, "score_pair", guarded)
    outcome = report.validate(tmp_path, tmp_path)
    assert report.validate(tmp_path, tmp_path) == outcome
    for result in outcome["cases"].values():
        assert result["coverage"] == {"parent": 4, "revised": 4}
        assert (
            sum(e["observed_sequence"] for e in result["sequences"]["parent"].values())
            == 4
        )
    assert report.quiet_validation(tmp_path, 10, outcome) == (4, 4)
    assert "benchmark_test" not in outcome
    assert outcome["test_accessed"] is False


def test_validation_cannot_start_without_frozen_models(tmp_path, monkeypatch):
    monkeypatch.setattr(
        report.validation.original,
        "load_validation",
        lambda: pytest.fail("validation opened"),
    )
    with pytest.raises(FileNotFoundError):
        report.validate(tmp_path, tmp_path)
