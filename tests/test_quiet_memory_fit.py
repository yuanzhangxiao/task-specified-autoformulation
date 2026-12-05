"""Protected quiet observations and exact conditional linear constraints."""

from itertools import product

import numpy as np
import pytest

from autoformalism.research import quiet_memory_fit as fit
from autoformalism.research.constant_input_turns import constant_input_turns
from autoformalism.research.memory_turn_constraints import turn_constraints
from autoformalism.research.trajectory_shape_revision import measure_shape
from tests.test_constrained_memory_fit import example


def quiet(event, values, tolerance):
    return {"event": event, "observed_values": values, "tolerance": tolerance}


def test_quiet_constraints_follow_parent_and_existing_feature_domain():
    t = [0, 1, 2]
    vals = [[0, 0, 0], [1, 1, 1], [1, 2, 3]]
    rows = [
        {"id": f"train_{j}", "time": t, "targets": {"y": v}} for j, v in enumerate(vals)
    ]
    panel = {
        "events": {
            r["id"]: {"features": {"quiet_level": v}}
            for r, v in zip(rows, [True, False, None], strict=True)
        }
    }
    protected = fit.quiet_constraints(rows, "y", panel, 1)
    assert protected == [quiet("train_0", [0, 0, 0], 0.1)]
    assert fit.quiet_constraints(list(reversed(rows)), "y", panel, 1) == protected
    panel["events"]["train_1"] = {"error": "upstream failure"}
    assert fit.quiet_constraints(rows, "y", panel, 1) == protected
    with pytest.raises(ValueError, match="applicability"):
        fit.quiet_constraints(rows, "y", panel, 50)
    with pytest.raises(ValueError, match="fitting events"):
        fit.quiet_constraints(rows[:2], "y", panel, 1)
    with pytest.raises(ValueError, match="finite"):
        fit.quiet_constraints(rows, "y", panel, np.nan)


def test_quiet_point_and_range_match_shape_verdict_including_boundary():
    target = [0, 0, 0]
    c = quiet("train_x", target, 1)
    for vals in product([-2, -1, -0.01, 0, 1, 1.01, 2], repeat=3):
        out = fit.audit_quiet([c], {"train_x": vals})
        expected = measure_shape([0, 1, 2], target, vals, 10)["features"]["quiet_level"]
        assert out["passed"] is expected
    assert fit.audit_quiet([], {}) == {"applicable": False, "passed": True, "rows": []}
    with pytest.raises(ValueError, match="distinct"):
        fit.audit_quiet([c, c], {"train_x": target})
    with pytest.raises(ValueError, match="distinct"):
        fit.audit_quiet([c | {"event": "val_x"}], {"val_x": target})
    with pytest.raises(ValueError, match="Invalid quiet"):
        fit.audit_quiet([c], {"train_x": [np.nan] * 3})


def test_auxiliary_levels_encode_the_two_quiet_checks_with_independent_offsets():
    keys = ("train_left", "train_right")
    c = [quiet(k, [v, v, v], 1.0) for k, v in zip(keys, [0, 1000], strict=True)]
    offsets = {
        k: np.array(bound["observed_values"]) for k, bound in zip(keys, c, strict=True)
    }
    design = {
        k: np.array([[0, 0], [v, 0], [0, 1]])
        for k, v in zip(keys, [1, -1], strict=True)
    }
    a = np.eye(2)
    d, rows, rhs = fit._joint_design(
        a, np.array([[0, 1]]), np.array([-2]), design, offsets, c
    )
    assert (
        rows.shape == (25, 4) and np.array_equal(a, d[:, :2]) and np.all(d[:, 2:] == 0)
    )
    for x in product([-2, -1, -0.5, 0, 0.5, 1, 2], repeat=2):
        pred = {k: offsets[k] + design[k] @ x for k in keys}
        lower = [min(pred[k]) - offsets[k][0] for k in keys]
        assert (
            bool(np.all(rows @ np.r_[x, lower] >= rhs))
            == fit.audit_quiet(c, pred)["passed"]
        )


def generated_case(transient_initial=0.0, epsilon=0.01):
    model, _, _ = example(exact=True)
    model.update(latent_initial=0.0, gain=1.0, decay=0.5, input_centers=[0.0])
    model["terms"] = [{"kind": "level", "channels": ["y"], "coefficient": -0.8}]
    t = np.linspace(0, 5, 51)
    rows = []
    for j, driver in enumerate([0, 1, -1]):
        signals = {"u": np.full_like(t, driver)}
        observed = fit.profile.family.forecast(
            model | {"latent_initial": transient_initial if driver else 0.0},
            t,
            driver,
            signals,
        )
        rows.append(
            {
                "id": f"train_{j}",
                "time": t,
                "targets": {"y": observed},
                "supplied": signals,
            }
        )
    trigger = constant_input_turns(
        rows,
        "y",
        supplied_names=["u"],
        interpolation="continuous_piecewise_linear",
        exact_observations=True,
        min_uniform_error=epsilon,
    )
    turns = turn_constraints(rows, "y", trigger)
    m, o, events, d, s = fit.profile._problem(model, rows, turns)
    panel = {
        "events": {
            r["id"]: measure_shape(t, r["targets"]["y"], r["targets"]["y"], s)
            for r in rows
        }
    }
    quiets = fit.quiet_constraints(rows, "y", panel, s)
    args = (model, events, turns, d, m, o, s, -0.8, 0.5)
    return args, quiets


def test_joint_endpoint_replays_exact_shared_preparation_and_both_features():
    args, quiets = generated_case()
    result = fit.fit_quiet_cell(*args, quiets)
    assert result["status"] == "conditional_optimum"
    assert result["train_nmse"] < 1e-15
    assert result["audit"]["passed"] and result["quiet_audit"]["passed"]
    assert result["certificate"]["auxiliary_lower_levels"] == len(quiets) == 1
    with pytest.raises(ValueError, match="differ from fitting"):
        fit.fit_quiet_cell(*args, [quiets[0] | {"tolerance": 1000}])
    with pytest.raises(ValueError, match="differ from fitting"):
        fit.fit_quiet_cell(*args, [quiets[0] | {"observed_values": [0.05] * 51}])


def test_duplicate_inputs_with_incompatible_quiet_and_turn_are_cell_infeasible():
    model, rows, turns = example()
    m, o, events, d, s = fit.profile._problem(model, rows, turns)
    panel = {
        "events": {
            k: measure_shape(e.time, e.target, e.target, s) for k, e in events.items()
        }
    }
    quiets = fit.quiet_constraints(rows, "y", panel, s)
    args = (model, events, turns, d, m, o, s, -0.5, 1.5)
    assert fit.fit_quiet_cell(*args, quiets)["status"] == "conditional_lp_infeasible"
    assert fit.fit_quiet_cell(*args, [])["audit"]["passed"]


def test_compact_lp_and_solver_failure_remain_unresolved(monkeypatch):
    args, quiets = generated_case()
    monkeypatch.setattr(fit.profile, "_phase_one", lambda *args: 4)

    def fail(*args):
        raise ValueError("numerical solver failure")

    monkeypatch.setattr(fit.profile, "constrained_least_squares", fail)
    result = fit.fit_quiet_cell(*args, quiets)
    assert (
        result["primary_status"]
        == result["fallback_status"]
        == result["status"]
        == "unresolved"
    )
    assert result["primary_lp_status"] == 4
    assert result["reason"] == "numerical solver failure"


def test_sparse_fallback_matches_compact_optimum_when_quiet_constraint_is_active(
    monkeypatch,
):
    args, quiets = generated_case(transient_initial=0.3, epsilon=0.03)
    primary = fit.fit_quiet_cell(*args, quiets)
    assert primary["status"] == "conditional_optimum"
    phase = fit.profile._phase_one

    def force_separation(rows, rhs, objective):
        return 4 if objective.shape[1] == 3 else phase(rows, rhs, objective)

    monkeypatch.setattr(fit.profile, "_phase_one", force_separation)
    sparse = fit.fit_quiet_cell(*args, quiets)
    assert sparse["primary_status"] == "unresolved"
    assert sparse["status"] == sparse["fallback_status"] == "conditional_optimum"
    assert sparse["certificate"]["quiet_cut_count"] >= 1
    assert sparse["certificate"]["separation_solves"] >= 2
    assert sparse["quiet_audit"]["passed"] and sparse["audit"]["passed"]
    assert sparse["train_nmse"] == pytest.approx(primary["train_nmse"], abs=1e-12)


def test_no_fallback_on_full_lp_infeasibility(monkeypatch):
    args, quiets = generated_case()
    monkeypatch.setattr(fit.profile, "_phase_one", lambda *args: 2)
    monkeypatch.setattr(
        fit, "_bounded_separation", lambda *args: pytest.fail("unexpected fallback")
    )
    assert fit.fit_quiet_cell(*args, quiets) == {
        "status": "conditional_lp_infeasible",
        "lp_status": 2,
    }


def test_conflicting_full_and_relaxed_lp_status_is_unresolved(monkeypatch):
    args, quiets = generated_case()
    monkeypatch.setattr(
        fit.profile, "_phase_one", lambda c, r, a: 0 if a.shape[1] == 3 else 2
    )

    def fail(*args):
        raise ValueError("numerical failure")

    monkeypatch.setattr(fit.profile, "constrained_least_squares", fail)
    result = fit.fit_quiet_cell(*args, quiets)
    assert result["status"] == "unresolved"
    assert result["reason"] == "inconsistent_full_and_relaxed_lp"
