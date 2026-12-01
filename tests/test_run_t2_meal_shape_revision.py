"""Verify the second-round target safeguards and authentic matched replays."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import run_t2_meal_shape_revision as run


def summary(loss: float) -> dict:
    return {
        "meal_events": 1,
        "late_events": 1,
        "peak_time_mae_min": loss,
        "rise_mae": loss,
        "late_change_mae": loss,
        "target_nmse": dict.fromkeys(run.prior.base.TARGETS, loss),
        "nmse": loss,
    }


def test_guards_require_both_fitting_and_selection_per_target():
    fit = {n: summary(0.1) for n in run.OPTIONS}
    fit["parent"] = summary(1.0)
    select = deepcopy(fit)
    fit["pulse_history"]["target_nmse"]["I"] = 1.2
    select["protected_pulse_history"]["target_nmse"]["U"] = 1.01
    select["protected_pulse_recovery"] = summary(1.2)
    select["meal_feedback"] = summary(0.5)
    chosen = run.select(fit, select, 1.0)
    assert chosen["selected"] == "meal_feedback"
    assert chosen["shape_only"] == "pulse_history"
    assert chosen["guard_failures"]["pulse_history"] == ["fit.I"]
    assert chosen["guard_failures"]["protected_pulse_history"] == ["selection.U"]
    select["meal_feedback"]["nmse"] = 2
    assert run.select(fit, select, 1.0)["selected"] == "parent"


def test_shape_recovers_second_peak_and_detects_its_removal():
    t = np.linspace(0, 160, 161)
    meal = np.where((t == 10) | (t == 70), 1.0, 0.0)

    def bump(c):
        return 30 * np.maximum(0, 1 - abs(t - c) / 20)

    actual = 25 + bump(40) + bump(100)
    truth = {"Gp": np.full_like(t, 100.0), "I": actual, "U": np.ones_like(t)}
    row = {
        "time": t,
        "inputs": {run.prior.base.MEAL: meal, run.prior.base.INFUSION: 0 * meal},
        "targets": truth,
    }
    var = dict.fromkeys(truth, 1.0)
    exact = run.event(row, truth, var, 25)
    assert exact["checks"]["split_peaks"]
    missing = run.event(row, truth | {"I": actual - bump(100)}, var, 25)
    assert not missing["checks"]["split_peaks"] and missing["checks"]["endpoint"]
    assert missing["late_change_error"] == pytest.approx(30)
    assert missing["prominent_peaks"] == {"observed": [40.0, 100.0], "forecast": [40.0]}
    assert run.totals({"one": missing})["checks"]["split_peaks"]["matched"] == 0


def test_assess_authenticates_inherited_parent_and_selected(tmp_path, monkeypatch):
    source, out = tmp_path / "old", tmp_path / "new"
    key = "train_001"
    y = {"Gp": [100] * 5, "I": [25, 40, 30, 26, 25], "U": [3] * 5}
    row = {
        "time": [0, 40, 80, 120, 160],
        "targets": y,
        "inputs": {
            run.prior.base.MEAL: [0, 1, 0, 0, 0],
            run.prior.base.INFUSION: [0] * 5,
        },
    }
    variance = dict.fromkeys(y, 1)
    saved = run.sealed_write(
        source / "curves" / "full" / f"{key}.json",
        {
            "event": key,
            "role": "full",
            "fold": "full",
            "variances": variance,
            "time": row["time"],
            "inputs": row["inputs"],
            "observed": y,
            "predictions": {"parent": y, "history_joint": y, "selected": y},
        },
    )
    previous = {"curves": {"full": {key: saved["artifact_sha256"]}}}
    chosen = {
        "assessment_ids": [key],
        "variances": variance,
        "artifact_sha256": "frozen",
        "selected": "pulse_history",
    }
    endpoints = {n: {} for n in run.OPTIONS}
    endpoints["parent"] = {"parent": {"basal_level": 25}}
    offsets = {n: i + 1 for i, n in enumerate(run.NEW)}

    def predict(name, ep, row):
        return {n: np.asarray(a) + offsets[name] for n, a in row["targets"].items()}

    monkeypatch.setattr(run, "predictions", predict)
    args = (source, out, "full", {key: row}, previous, chosen, endpoints, "full")
    hashes, scores = run.assess(*args)
    assert scores["selected"][key]["nmse"] == 1
    assert scores["previous_selected"][key]["nmse"] == 0
    assert run.assess(*args)[0] == hashes
    with pytest.raises(ValueError, match="Changed"):
        run.older(source / "curves" / "full" / f"{key}.json", "wrong")
    with pytest.raises(ValueError, match="disagrees"):
        run.assess(
            source,
            out,
            "full",
            {key: row | {"time": [1, 2, 3, 4, 5]}},
            previous,
            chosen,
            endpoints,
            "full",
        )


def test_count_nested_recovery_start_within_shared_budget():
    ids, family = ["train_000"], "protected_pulse_recovery"
    endpoint = {
        "family": family,
        "fit_ids": ids,
        "budget": 480,
        "nfev": 240,
        "warm_nfev": 88,
        "recovery_nfev": 152,
        "qualified": True,
    }
    run.verify_fit(endpoint, ids, family)
    with pytest.raises(ValueError, match="accounting"):
        run.verify_fit(endpoint | {"nfev": 152}, ids, family)
    with pytest.raises(ValueError, match="allowance"):
        run.verify_fit(endpoint | {"nfev": 481}, ids, family)
