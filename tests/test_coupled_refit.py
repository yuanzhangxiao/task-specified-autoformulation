"""Numerical checks for matched block optimization, independent of campaign I/O."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import feedback_windows
from autoformalism.research.feature_refit import _square
from scripts import coupled_refit as solver
from tests.test_feedback_probes import packet as packet

__all__ = ["packet"]


def _evidence(packet):
    return feedback_windows.assess(
        packet["report"],
        packet["curves"],
        packet["fit"]["scales"],
        train=packet["train"],
    )


def _search(packet, keys=("k",), goal="window", budget=60):
    return solver.BlockSearch(packet, packet, _evidence(packet), keys, goal, budget)


def test_equal_event_and_target_weights_on_unequal_grids():
    # A third event between these slices is excluded, as is each initial sample.
    regions = (slice(0, 3), slice(7, 12))
    x = np.random.default_rng(17).normal(size=(2, 12, 4))
    x[:, [0, 3, 4, 5, 6, 7]] = 1e6
    residuals = solver._mean_levels(x, regions)
    assert residuals.shape == (12, 4)
    expected = []
    for block in (x[:, 1:3], x[:, 8:12]):
        y = block[..., 0]
        derivative = 2 * np.mean(y[..., None] * block[..., 1:], axis=(0, 1))
        expected.append(np.r_[np.mean(y**2), derivative])
    np.testing.assert_allclose(_square(residuals), np.mean(expected, axis=0))


def test_projection_uses_only_residual_energy_in_active_span():
    rows = np.array([[3.0, 1.0, 1e-6, 0.0], [4.0, 0.0, 0.0, 0.0]])
    p = solver.projection(rows)
    assert p["rank"] == 1 and p["fraction"] == pytest.approx(9 / 25)
    assert solver.projection(rows[:, [0, 3]])["fraction"] == 0
    assert solver.projection(rows[:, [3, 1]])["fraction"] == 0
    rows[1, 2] = 1e-6
    assert solver.projection(rows)["rank"] == 2
    assert solver.projection(rows)["fraction"] == pytest.approx(1)


def test_budget_relaxes_only_unpaired_levels_and_keeps_old_caps(packet):
    strict = _search(packet, goal="levels")
    budget = _search(packet, goal="level_budget")
    assert strict.protected.keys() - budget.protected.keys() == {
        "level/train_0/y",
        "level/train_0/z",
    }
    assert budget.protected.items() <= strict.protected.items()
    np.testing.assert_array_equal(budget.caps, strict.caps)
    np.testing.assert_array_equal(budget.budgets, strict.budgets)
    errors = strict.reference.copy()
    errors[:, 1] += 0.01
    errors[:, -1] += 1
    # The exposed event remains guarded but is outside the objective.
    objective = _square(strict._objective(errors))
    np.testing.assert_allclose(objective, _square(budget._objective(errors)))
    assert objective[0] == pytest.approx(0.01**2 / 6)
    assert min(v[0] for v in budget.additional_guards(errors)) < 0
    errors[:, -1] = strict.reference[:, -1]
    assert min(v[0] for v in budget.additional_guards(errors)) >= 0
    assert min(v[0] for v in strict.additional_guards(errors)) < 0


@pytest.mark.parametrize("goal", solver.GOALS)
def test_only_selected_coordinates_move_and_differentiate_in_order(packet, goal):
    search = _search(packet, keys=("k", "a", "h"), goal=goal)
    locked = packet["fit"]["parameters"]
    p = np.array([-0.1, 0.015, -0.013])
    params = dict(zip(search.e.keys, search.decode(p), strict=True))
    assert params["b"] == locked["b"] and params["c"] == locked["c"]
    assert (
        params["k"] < locked["k"]
        and params["a"] > locked["a"]
        and params["h"] < locked["h"]
    )
    np.testing.assert_allclose(search.encode(search.decode(p)), p)
    actual = search.evaluate(p, True)
    assert all(v.shape[-1] == 4 for v in actual)
    for j, step in enumerate(1e-5 * np.eye(3)):
        left, right = search.evaluate(p - step), search.evaluate(p + step)
        for result, x, y in zip(actual, left, right, strict=True):
            fd = (y[..., 0] - x[..., 0]) / (2e-5)
            np.testing.assert_allclose(result[..., 1 + j], fd, atol=2e-6, rtol=2e-6)


def test_direct_sign_bound_preserved_under_recentring(packet, monkeypatch):
    def limit(engine, ref):
        return {"k": {"sign": 1, "minimum": 0.7}}

    monkeypatch.setattr(solver.intervention_guards, "bounds", limit)
    search = _search(packet)
    assert search.decode(search.lo)[search.e.keys.index("k")] == pytest.approx(0.7)
    monkeypatch.setattr(
        solver.intervention_guards,
        "bounds",
        lambda *_: {"k": {"sign": 1, "minimum": 0.85}},
    )
    with pytest.raises(ValueError, match="bounds"):
        _search(packet)


def test_perfect_comparator_freezes_original_window_without_dividing_by_zero(packet):
    corrected = deepcopy(packet["curves"])
    for c in corrected:
        c["predicted"] = c["observed"]
    e = solver.refit_feedback.engine_for(packet)
    old, now = solver.anchors(e, _evidence(packet), packet["curves"], corrected)
    assert old.window == now.window
    assert old.unit == now.unit > 0
    assert max(old.base.values()) > 0 and max(now.base.values()) == 0
    assert now.compare(corrected)["window_rmse"] == 0


def test_known_rare_gain_recovered_from_two_starts(packet):
    before = deepcopy(packet["fit"])
    shots = [solver.optimize(_search(packet), i) for i in (0, 1)]
    assert packet["fit"] == before
    assert shots[0]["initial"] != shots[1]["initial"]
    for trial in shots:
        assert trial["success"] and trial["terminal_matches"]
        expected = before["parameters"] | {"k": 0.3}
        assert trial["parameters"] == pytest.approx(expected)
        assert trial["before"] == pytest.approx(1)
        assert trial["objective"] < 1e-12
        assert 0 < trial["jacobians"] <= trial["calls"] <= trial["budget"]
        local = trial["local_projection"]
        assert local["objective"]["fraction"] == pytest.approx(1)
        assert all(q["rank"] == 0 for q in local["unexposed"].values())


def test_budget_exhaustion_preserves_feasible_checkpoint(packet):
    shot = solver.optimize(_search(packet, budget=2), 1)
    assert shot["stop"] == "budget" and shot["calls"] == shot["budget"] == 2
    assert not shot["success"] and not shot["terminal_matches"]
    assert shot["parameters"] and shot["objective"] <= shot["before"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"keys": []},
        {"keys": ["k", "k"]},
        {"keys": ["unknown"]},
        {"keys": ["c"]},
        {"budget": 1},
        {"budget": 2.0},
        {"goal": "unconstrained"},
    ],
)
def test_invalid_or_fixed_coordinates_and_budgets_rejected(packet, kwargs):
    with pytest.raises(ValueError, match="Invalid coupled"):
        _search(packet, **kwargs)


def test_invalid_start_and_stale_endpoint_rejected(packet):
    search = _search(packet)
    for start in (-1, 2, False):
        with pytest.raises(ValueError, match="two starts"):
            solver.optimize(search, start)
    assert search.calls == 0
    search.reference[0, 1, 0] += 0.01
    with pytest.raises(ValueError, match="Mismatched"):
        solver.optimize(search, 0)
