"""Compare protected gradients and objective values with direct rollout."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.graph_gains import constraints, local, revision
from tests.test_graph_gains_local import InputGraph, setup
from tests.test_graph_gains_revision import arguments


@pytest.mark.parametrize("dynamic", [True, False])
def test_constraint_derivatives_including_unmatched_active_rows(dynamic):
    model, rows, _, prior = setup()
    keys = local.contrasts(rows, prior, model)["w"]
    extra = deepcopy(rows[0])
    extra["trajectory_id"] = "unique"
    next(iter(extra["targets"].values()))[0] += 1
    g = InputGraph(model, "w", dynamic)
    task = local.Difference(g, [*rows, extra], prior, keys, protect=True)
    assert len(task.levels) == 2
    state = constraints.Constrained(task, 10)
    x = task.initial.copy() * 0.92
    step = np.ones_like(x) * 0.1
    err = task.matrix(x)
    val = state.objective(state.at(x))
    np.testing.assert_allclose(val[0], err[:, 0] @ err[:, 0])
    np.testing.assert_allclose(val[1:], 2 * err[:, 0] @ err[:, 1:])
    grad = state.jacobian(x)
    numerical = (state.margin(x + step * 1e-5) - state.margin(x - step * 1e-5)) / 2e-5
    np.testing.assert_allclose(grad @ step, numerical, rtol=1e-5, atol=3e-6)
    assert len(state.observations) == 4


def test_budget_and_incumbent_selection():
    model, rows, _, prior = setup()
    keys = local.contrasts(rows, prior, model)["w"]
    g = InputGraph(model, "w", True)
    task = local.Difference(g, rows, prior, keys, protect=True)
    with pytest.raises(ValueError, match="budget"):
        constraints.solve(task, 0)
    initial, log = constraints.solve(task, 1)
    np.testing.assert_array_equal(initial, task.initial)
    assert log["evaluations"] == 1 and not log["changed"]
    _, log = task.solve()
    assert log["evaluations"] <= local.BUDGET
    assert log["changed"]
    assert np.all(np.array(log["retained_losses"]) <= np.array(log["initial_losses"]))


def test_mode_bound_to_checkpoint(tmp_path):
    option, chosen, rows = arguments()
    result = revision.refine(tmp_path, option, chosen, rows, protect=True)
    assert result["choice"]
    with pytest.raises(ValueError, match="frozen artifact differs"):
        revision.refine(tmp_path, option, chosen, rows)


def test_identical_points_cannot_win_from_solver_roundoff(monkeypatch):
    """The constrained optimizer may find no feasible improving move."""
    model, rows, c, prior = setup()
    keys = local.contrasts(rows, prior, model)["w"]
    monkeypatch.setattr(
        constraints, "solve", lambda task, _: (task.initial.copy(), {"changed": False})
    )
    monkeypatch.setattr(local, "compare", lambda *_: {"accepted": True, "reasons": []})
    result = local.attempt(model, rows, c, prior, "w", keys, False, protect=True)
    assert result["review"]["reasons"] == ["unchanged"]
    assert not result["review"]["accepted"]
    assert local.choose({"raw": result}) is None
