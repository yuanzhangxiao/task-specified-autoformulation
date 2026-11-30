"""Check shared-grid selection and causal pulse propagation."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import run_t2_sequence_revision as trial


def _event():
    t = np.arange(151.0)
    z = np.zeros_like(t)
    return {
        "trajectory_id": "train_000",
        "time": t,
        "inputs": {trial.base.MEAL: z, trial.base.INFUSION: z},
        "auxiliaries": {"Gt": 110 + z, "Uii": 1 + z, "EGP": 1.4 + z},
        "targets": {"Gp": 150 + z, "I": 18 + z, "U": 3 + z},
    }


def test_forecast_nested_null_causal_propagation_and_known_analytic_pulse():
    row = _event()
    parent = trial.base.fit([row], "glucose_suppression", 0, 1, substeps=8)
    parent["parameters"].update(log_tau_insulin=np.log(8.0), d_action=1.0)
    initial = {"parent": parent, "choice": None, "calibration": None}
    baseline = trial.predict(initial, row)
    cal = {
        "target_scale": 5.0,
        "level": 18.0,
        "references": {"Gt": 100.0},
        "source_scales": {"Gt": 10.0},
    }
    edit = {
        "target": "I",
        "revision": {"kind": "pulse", "source": "Gt", "direction": 1},
        "gain": 1.0,
        "tau": 4.0,
    }
    model = initial | {"choice": edit, "calibration": cal}
    actual = trial.predict(model, row)
    t = row["time"]
    delta = 5.0 * (np.exp(-t / 8) - np.exp(-t / 4))
    np.testing.assert_allclose(actual["I"] - baseline["I"], delta, atol=2e-4)
    np.testing.assert_array_equal(actual["Gp"], baseline["Gp"])
    assert actual["U"].max() > baseline["U"].max()
    assert min(actual["U"]) >= 1
    poisoned = deepcopy(row)
    for name in poisoned["targets"]:
        poisoned["targets"][name][1:] = np.nan
    for name, p in trial.predict(model, poisoned).items():
        np.testing.assert_array_equal(p, actual[name])
    for name, p in trial.predict(model | {"choice": edit | {"gain": 0}}, row).items():
        np.testing.assert_allclose(p, baseline[name], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="adapter"):
        trial.predict(model | {"choice": edit | {"target": "U"}}, row)


def test_grid_uses_only_fitting_variation_and_rescales_time():
    note = {
        "calibration": {"references": {"x": 5}, "source_scales": {"x": 1}},
        "revisions": [
            {"kind": "pulse", "source": "x", "direction": i} for i in (-1, 1)
        ],
    }
    events = [{"time": [0, 100], "observed": {"x": [6.0, 0.0]}}]
    grid = trial.candidate_grid({"Y": note}, events)
    assert len(grid) == 1 + len(trial.GAINS) * len(trial.DURATIONS)
    assert grid[0] is None
    assert {x["revision"]["direction"] for x in grid[1:]} == {1}
    assert {x["tau"] for x in grid[1:]} == {1.0, 3.0, 10.0}


def test_equal_forecast_budgets_guard_and_abstention():
    parent = {
        "nmse": 1.0,
        "fasting_mae": 2.0,
        "rise_mae": 1.0,
        "false_sequences": 0,
        "captured_sequences": 0,
        "sequence_loss": 1.0,
    }
    candidates = [
        {"choice": None, "metrics": parent},
        {
            "choice": {"gain": 1},
            "metrics": parent
            | {
                "nmse": 0.5,
                "fasting_mae": 3.0,
                "captured_sequences": 1,
                "sequence_loss": 0.2,
            },
        },
        {
            "choice": {"gain": 2},
            "metrics": parent
            | {"nmse": 1.049, "captured_sequences": 1, "sequence_loss": 0.4},
        },
    ]
    assert trial.select(candidates, True) == {"parent": 0, "nmse": 1, "ordered": 2}
    assert trial.select(candidates, False)["ordered"] == 0
    with pytest.raises(ValueError, match="unchanged"):
        trial.select(candidates[1:], True)


def test_upstream_pulse_propagates_to_a_distinct_downstream_equation():
    row = _event()
    parent = trial.base.fit([row], "glucose_suppression", 0, 1)
    parent["parameters"].update(i_glucose=1.0, i_offset=3.0)
    stable = {"parent": parent, "choice": None, "calibration": None}
    original = trial.predict(stable, row)
    choice = {
        "target": "Gp",
        "revision": {"kind": "pulse", "source": "Gt", "direction": 1},
        "gain": 1.0,
        "tau": 5.0,
    }
    cal = {
        "target_scale": 5.0,
        "level": 150.0,
        "references": {"Gt": 100.0},
        "source_scales": {"Gt": 10.0},
    }
    new = trial.predict(stable | {"choice": choice, "calibration": cal}, row)
    assert original["Gp"][0] == pytest.approx(new["Gp"][0])
    assert np.max(new["Gp"] - original["Gp"]) > 0.1
    assert np.max(new["I"] - original["I"]) > 0.1
    bad = {"kind": "pulse", "source": "supplied_future_outcome", "direction": 1}
    with pytest.raises(ValueError, match="Undeclared"):
        trial.predict(
            stable | {"choice": choice | {"revision": bad}, "calibration": cal}, row
        )


def test_persisted_selection_binds_parent_uses_cached_scores(tmp_path, monkeypatch):
    row = _event()
    parent = trial.base.fit([row], "glucose_suppression", 0, 1)
    # Flat controls give no missing rise; the no-edit choice is retained.
    result = trial.choose(
        "demo", parent, [row], [row], {"Gp": 1.0, "I": 1.0, "U": 1.0}, "plan", tmp_path
    )
    assert result["choices"] == {"parent": 0, "nmse": 0, "ordered": 0}
    assert result["selection_event_forecasts"] == 1

    def fail(*args):
        pytest.fail("Resumed selection recomputed the candidate forecast")

    monkeypatch.setattr(trial, "score", fail)
    assert (
        trial.choose(
            "demo",
            parent,
            [row],
            [row],
            {"Gp": 1.0, "I": 1.0, "U": 1.0},
            "plan",
            tmp_path,
        )
        == result
    )
    with pytest.raises(ValueError, match="identity"):
        trial.choose(
            "demo",
            parent,
            [row],
            [row],
            {"Gp": 1.0, "I": 1.0, "U": 1.0},
            "changed",
            tmp_path,
        )
