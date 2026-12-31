"""Control the difference between structural impossibility and an open sign."""

from dataclasses import replace

import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.robust_transfer import preflight
from tests.test_protected_functions_routes import matched_problem
from tests.test_robust_transfer_deploy import fixture


def test_floating_signs_and_zero_lag_are_handled_conservatively():
    p, point, _, _, _ = fixture()
    verdict = preflight.signs(p.data, point)
    assert verdict["status"] == "unresolved"
    assert verdict["gaps"]["y1"][0]["reason"] == "unrestricted_factor"
    assert preflight.signs(p.data, point, nonnegative=("u1",))["status"] == "sufficient"
    with pytest.raises(ValueError):
        preflight.signs(p.data, point, nonnegative=("y1",))
    assert preflight.signs(p.data, None) == {"status": "no_differential_model"}


def test_failures_propagate_until_the_joint_orthant_is_invariant():
    model = Model(
        ("stock", "zero"),
        (
            Flow(("+y1",), "level", ("z1",)),
            Flow(("+z1",), "level", ("z2",)),
            Flow(("+z2",), "level", ("u1",)),
            Flow(("-y1",), "level", ("y1", "u1")),
        ),
    )
    states = {"y1", "z1", "z2"}
    signs = preflight.inward(model, [1] * 4, states, {"y1", "z1"})
    assert len(signs["gaps"]) == 3 and signs["status"] == "unresolved"
    squared = replace(
        model,
        flows=(*model.flows[:2], Flow(("+z2",), "sat", ("u1", "u1")), model.flows[-1]),
    )
    assert (
        preflight.inward(squared, [1] * 4, states, {"y1", "z1"})["status"]
        == "sufficient"
    )
    assert (
        preflight.inward(squared, [1] * 4, states, {"y1"}, extra="z2")["status"]
        == "unresolved"
    )
    with pytest.raises(ValueError):
        preflight.inward(model, [1] * 4, {"z1"}, {"y1"})


def test_loss_that_does_not_vanish_at_zero_and_signed_attack():
    for kind in ("hill", "level", "sat", "tanh", "sin", "log"):
        assert (
            preflight.obstruction(Flow(("-y1",), kind, ("y1",)), 1, "y1", set()) is None
        )
    f = Flow(("-y1",), "inhibit", ("y1",))
    assert preflight.obstruction(f, 1, "y1", set()) == "negative_multiplier"
    assert preflight.obstruction(f, -1, "y1", set()) is None
    assert (
        preflight.obstruction(Flow(("+y1",), "sin", ("u1",)), 1, "y1", {"u1"})
        == "periodic_factor"
    )
    assert (
        preflight.obstruction(
            Flow(("+z1",), "level", ("y1", "u2", "z2")), 1, "z1", {"y1", "z2"}
        )
        == "unrestricted_factor"
    )


def test_graph_floor_needs_no_fitted_coefficients_and_noisy_data_are_out_of_scope():
    problem, _, parent = matched_problem()
    t = problem.data
    result = preflight.history(t, parent["model"])
    assert result["bound"] > 0 and result["bound"] <= parent["result"]["loss"] + 1e-10
    assert result["conditional"][0]["source"] == "u2"
    assert result["conditional"][0]["bound"] == result["bound"]
    with pytest.raises(ValueError):
        preflight.history(replace(t, noisy=True), parent["model"])
