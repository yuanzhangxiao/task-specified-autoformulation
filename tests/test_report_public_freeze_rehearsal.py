"""Sealed public reporting, scoring identities and abstention coverage."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_public_freeze_rehearsal import render, verify_curves


def example():
    training = {
        "contract": {"targets": ["T", "x"], "units": {"T": "K", "x": "mm"}},
        "scales": {"T": 2.0, "x": 0.5},
        "split": {"fit": ["train_000"], "diagnosis": [], "confirmation": ["train_001"]},
        "rows": {
            "affine": {
                "fit": {"mean": 0.02},
                "stage": "base",
                "admission": {"eligible": False, "reasons": ["mechanism unresolved"]},
            },
            "latent": {"status": "invalid"},
        },
    }
    development = {
        "primary": None,
        "diagnostic": "affine",
        "shortlist": [],
        "decisions": {"affine": "mechanism unresolved"},
        "descriptions": {
            "affine": {"equations": ["dT/dt = a"], "initializations": ["x(0) = 1"]}
        },
        "scores": {
            "affine": {
                "mean": 1.0,
                "by_target": {"T": 0.0, "x": 2.0},
                "events": {
                    "val_000": {
                        "mean": 1.0,
                        "targets": {"T": {"nmse": 0.0}, "x": {"nmse": 2.0}},
                    }
                },
            }
        },
        "curves": {
            "val_000": {
                "time": [0, 2],
                "observed": {"T": [2, 3], "x": [1, 1]},
                "predictions": {"affine": {"T": [2, 3], "x": [1, 2]}},
            }
        },
    }
    return training, development


def test_report_shows_explicit_abstention_and_only_promoted_forecast_counts(tmp_path):
    training, development = example()
    rules = {
        k: k
        for k in ("constructor", "revision_rule", "admission", "primary", "diagnostic")
    }
    plan = sealed_write(tmp_path / "plan.json", {"settings": rules})
    tasks = {}
    for task in ("cstr-hard", "t2-easy"):
        t = sealed_write(
            tmp_path / task / "training.json",
            training | {"plan": plan["artifact_sha256"]},
        )
        d = sealed_write(
            tmp_path / task / "development.json",
            development | {"training": t["artifact_sha256"]},
        )
        tasks[task] = {"development": d["artifact_sha256"]}
    sealed_write(tmp_path / "summary.json", {"test_data_opened": False, "tasks": tasks})
    markup = render(tmp_path).read_text()
    assert markup.count("Abstained. Diagnostic forecast: affine") == 2
    assert "Primary forecast: affine" not in markup
    assert "dT/dt = a" in markup and "x(0) = 1" in markup
    assert "mechanism unresolved" in markup
    assert (tmp_path / "t2-easy-validation.png").is_file()


def test_checks_target_scale_and_event_averaging():
    training, development = example()
    verify_curves(training, development)
    development["scores"]["affine"]["events"]["val_000"]["mean"] = 2.0
    with pytest.raises(ValueError, match="event NMSE"):
        verify_curves(training, development)


def test_refuses_wrong_split_and_missing_primary_forecast():
    training, development = example()
    with pytest.raises(ValueError, match="Primary forecast incomplete"):
        verify_curves(training, development | {"primary": "missing_model"})
    curves = {"test_000": development["curves"]["val_000"]}
    with pytest.raises(ValueError, match="validation event IDs"):
        verify_curves(training, development | {"curves": curves})
