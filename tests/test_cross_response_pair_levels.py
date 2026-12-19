"""Primal and lower-bound checks for the conditional pair diagnostic."""

from fractions import Fraction

import numpy as np
import pytest

from scripts.cross_response import pair_levels as levels
from scripts.cross_response import policy
from tests.test_cross_response_strict import setup


def test_exact_minimax_bound_needs_nonnegative_multipliers():
    # max{(2+x)^2,(2-x)^2} minimized at x=0.
    a = np.array([[[4, 2], [2, 1]], [[4, -2], [-2, 1]]])
    assert levels.bound(a, np.ones(2)) == 4
    assert levels.bound(a, np.array([1, 3])) == 3
    assert levels.solve(a)["excludes"]
    with pytest.raises(ValueError, match="certificate"):
        levels.bound(a, np.array([1, -1]))
    with pytest.raises(ValueError, match="certificate"):
        levels.bound(a, np.zeros(2))
    assert levels.bound(np.zeros_like(a), np.ones(2)) is None


def test_response_cap_is_a_constraint_not_an_objective():
    # Minimize x^2 subject to x >= 1.5. The active multiplier is 3.
    a = np.array([[[0, 0], [0, 1]], [[0, 0], [0, 1]], [[1.5, -0.5], [-0.5, 0]]])
    assert levels.bound(a, np.array([1, 0, 3])) == Fraction(9, 4)
    solution = levels.solve(a)
    assert solution["move"] == pytest.approx([1.5])
    assert solution["lower"] <= 2.25 + 1e-12
    assert levels.solve(a[:2])["excludes"] is False


def test_same_equation_replay_and_wrong_pair_rejection():
    model, rows, ref, curves, pair, _ = setup()
    new = policy._project(model, rows, curves, ref, pair)["model"]
    record = policy._recheck(new, "projection", 0, "test", rows, model, ref, pair)
    result = levels.inspect(model, record, rows, pair)
    assert result["status"] == "already_preserved"
    assert result["optimization"]["excludes"] is False
    with pytest.raises(ValueError, match="response"):
        levels.inspect(model, record, rows, pair | {"off": "other"})


def test_interior_reserves_slack_for_replay():
    q = np.array([[[4, -4], [-4, 4]], [[0, 0], [0, 0.5]]])
    fraction = levels.interior(q, [1.0])
    assert 0.75 < fraction < 1.0
    x = np.array([1.0, fraction])
    assert ((q @ x) @ x < 1.0).all()
    assert levels.interior(q, [-1]) == 1.0


def test_replay_requires_admitted_nonworsening_model(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts.cross_response import pair_levels_score as reader

    fit = {
        "status": "replayed_alternative",
        "check": {"eligible": True},
        "model": {"key": "q"},
        "trial": [0.3, 0.6],
        "reference": [0.4, 0.6],
    }
    out = tmp_path / "yes.json"
    sealed_write(out, {"plan": "first", "value": fit})
    assert reader._load_choice(out, fit, {"plan": "first"}) == fit["model"]
    with pytest.raises(ValueError, match="Wrong fit"):
        reader._load_choice(out, fit, {"plan": "next"})
    fit["trial"][0] += 0.2
    wrong = tmp_path / "failed.json"
    sealed_write(wrong, {"plan": "test", "value": fit})
    with pytest.raises(ValueError, match="Lost"):
        reader._load_choice(wrong, fit, {"plan": "test"})
