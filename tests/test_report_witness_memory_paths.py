"""Verify the figures and equations displayed for direct and delayed products."""

import numpy as np
import pytest

from scripts.report_witness_memory_paths import (
    _contrast,
    _families,
    contrast_curves,
    equation,
)


def test_equations_keep_direct_and_delayed_gains_on_the_correct_rhs():
    phi = {"inputs": ["u", "u"], "centers": [1.0, 1.0]}
    model = {
        "kind": "lag",
        "terms": [],
        "target": "y",
        "latent_state": "z",
        "drivers": ["v"],
        "input_centers": [0],
        "latent_initial": 0.5,
        "gain": 1,
        "decay": 2,
        "quadratic": phi | {"coefficient": 3},
        "quadratic_memory": phi | {"coefficient": -4},
    }
    observed, memory, initial = equation(model).splitlines()
    assert "+ 3 (u - (1))²" in observed
    assert "- 4 (u - (1))²" in memory
    assert "z(0) = 0.5" in initial
    with pytest.raises(ValueError, match="requires a memory equation"):
        equation(model | {"kind": "scalar"})


def test_contrast_figure_uses_weights_and_checks_the_saved_forecasts(tmp_path):
    def frame(key, observed, prediction):
        return {
            "id": key,
            "time": [0, 1, 2],
            "observed": observed,
            "predictions": {"Direct + delayed": prediction},
        }

    weights = {"train_a": "1/2", "train_b": "-1/2"}
    frames = [
        frame("train_a", [100, 103, 98], [100, 102, 99]),
        frame("train_b", [100, 101, 100], [100, 100, 100]),
    ]
    _, observed, curves = contrast_curves(frames, weights)
    np.testing.assert_allclose(observed, [0, 1, -1])
    np.testing.assert_allclose(curves["Direct + delayed"], [0, 1, -0.5])
    result = {
        "max_contrast_error": 0.5,
        "reversal_reproduced": True,
        "numerical_sign_tolerance": 1e-11,
    }

    def report(value):
        return _contrast(
            tmp_path, "a", frames, weights, "K", {"Direct + delayed": value}
        )

    assert "Yes" in report(result)
    assert (tmp_path / "a-contrast.png").read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="disagrees with saved"):
        report(result | {"max_contrast_error": 0.3})
    with pytest.raises(ValueError, match="common time grid"):
        contrast_curves([frames[0], frames[1] | {"time": [0, 1, 3]}], weights)


def test_fitting_report_separates_loss_limit_and_protected_features():
    family = {
        "term": {"inputs": ["u", "u"]},
        "grid_cells": 4,
        "statuses": {"feasible": 4},
        "verified": 4,
        "reversed": 4,
        "advanced": 0,
        "fitting_dispositions": {
            "exceeds_fitting_nmse": 1,
            "loses_protected_fitting_shape": 3,
        },
    }
    result = _families({"families": {"guided_1": family}})
    assert "1 exceeded the fitting NMSE limit" in result
    assert "3 met that limit but lost a feature" in result


def test_optional_rate_audit_matches_fitting_receipt(tmp_path):
    import hashlib

    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts.report_witness_memory_paths import _rate_audit

    assert _rate_audit(tmp_path, tmp_path, "even", {}) == ""
    (tmp_path / "train.json").write_bytes(b"training rows")
    group = {"events": ["train_0"], "witnesses": []}
    pid = sealed_write(tmp_path / "plan.json", {"protocol": "witness-memory-paths-1"})[
        "artifact_sha256"
    ]
    fit = sealed_write(tmp_path / "even/fitting.json", {"plan": pid, "group": group})
    directory = tmp_path / "even/contrast-rate-audit"
    detail = sealed_write(
        directory / "plan.json",
        {
            "protocol": "witness-memory-path-rate-audit-1",
            "post_hoc": True,
            "fitting_receipt": fit["artifact_sha256"],
            "fit_plan": pid,
            "group": "even",
            "fitting_events": ["train_0"],
            "target": "q",
            "public_train_sha256": hashlib.sha256(b"training rows").hexdigest(),
        },
    )
    sealed_write(
        directory / "summary.json",
        {"plan": detail["artifact_sha256"], "status": "no_trigger", "witnesses": []},
    )
    summary = {"groups": {"even": group}, "plan": pid, "target": "q", "unit": "K"}
    assert "Forecast selections were sealed" in _rate_audit(
        tmp_path, tmp_path, "even", summary
    )
    with pytest.raises(ValueError, match="differs from the reported"):
        _rate_audit(tmp_path, tmp_path, "even", summary | {"target": "w"})
