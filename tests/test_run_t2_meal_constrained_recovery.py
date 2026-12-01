"""Check fixed capacity, protected selection, and reproducible parent comparisons."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import run_t2_meal_constrained_recovery as run


def metric(matches, features, loss=1.0):
    return {
        "all_meal_checks_matched": list(range(matches)),
        "checks": {"a": {"matched": features}},
        "target_nmse": dict.fromkeys(("Gp", "I", "U"), loss),
        "nmse": loss,
        "meal_events": 1,
        "late_events": 1,
        "peak_time_mae_min": loss,
        "rise_mae": loss,
        "late_change_mae": loss,
    }


def test_prioritize_complete_events_with_strict_fit_and_selection_gates():
    panel = {
        "parent": metric(1, 5),
        "fixed96": metric(2, 7, 0.8),
        "constrained96": metric(3, 6, 0.9),
    }
    fit = deepcopy(panel)
    assert (
        run.select({"fit": fit, "selection": panel}, 1)["selected"] == "constrained96"
    )
    fit["constrained96"]["target_nmse"]["U"] = 1.1
    panel["fixed96"]["target_nmse"]["Gp"] = 1.2
    choice = run.select({"fit": fit, "selection": panel}, 1)
    assert choice["selected"] == "parent"
    assert choice["guard_failures"]["constrained96"] == ["fit.U"]
    assert choice["guard_failures"]["fixed96"] == ["selection.Gp"]


def test_calibration_cannot_enlarge_basis_or_change_upstream_equations():
    old = {
        "fit_ids": ["train_000"],
        "centers": [[1, 0.2], [0.4, 2]],
        "scale": [1, 0.5],
        "width": 0.5,
        "size": 96,
        "reference": {"parent": {}},
        "alpha": [1, 2],
        "beta": [3, 6],
    }
    new = old | {"alpha": [4, 7], "constraint_audit": {"status": "qualified"}}
    run.check_fixed(old, new, old["fit_ids"])
    for change in (
        {"alpha": [1, 2, 3]},
        {"reference": {}},
        {"size": 192},
        {"centers": []},
        {"fit_ids": ["train_001"]},
    ):
        with pytest.raises(ValueError, match="capacity"):
            run.check_fixed(old, new | change, old["fit_ids"])
    with pytest.raises(ValueError, match="documented"):
        run.check_fixed(old, old, old["fit_ids"])


def test_stored_selected_and_fixed_covary_on_the_same_registered_event(
    tmp_path, monkeypatch
):
    src, dst = tmp_path / "old", tmp_path / "new"
    i = "train_001"
    t = [0, 40, 80, 120, 160]
    obs = {"Gp": [100] * 5, "I": [20, 45, 28, 25, 25], "U": [3] * 5}
    u = {
        run.capacity.prior.base.MEAL: [0, 1, 0, 0, 0],
        run.capacity.prior.base.INFUSION: [0] * 5,
    }
    row = {"time": t, "targets": obs, "inputs": u}
    var = dict.fromkeys(obs, 1)
    cof = {
        "event": i,
        "fold": "full",
        "time": t,
        "observed": obs,
        "inputs": u,
        "variances": var,
        "predictions": {"parent": obs, "96": obs, "selected": obs},
    }
    rec = run.sealed_write(src / "curves" / "full" / f"{i}.json", {"value": cof})
    import_rect = {"full": {"curves": {i: rec["artifact_sha256"]}}}
    choices = {
        "full": {
            "artifact_sha256": "lock",
            "assessment_ids": [i],
            "selected": "constrained96",
            "variances": var,
        }
    }
    monkeypatch.setattr(
        run.capacity,
        "forecast",
        lambda *args: {n: np.array(v) + 1.0 for n, v in obs.items()},
    )
    args = (
        src,
        dst,
        "full",
        {i: row},
        import_rect,
        {"full": {"constrained96": {}}},
        choices,
    )
    curves, scores = run.evaluate(*args)
    assert scores["parent"]["metrics"]["nmse"] == 0
    assert scores["selected"]["metrics"]["nmse"] == 1
    assert scores["capacity_selected"] == scores["fixed96"]
    assert run.evaluate(*args)[0] == curves
    choices["full"]["artifact_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Decisions differ"):
        run.evaluate(*args)
