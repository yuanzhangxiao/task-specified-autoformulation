"""Check the private solver's hinge model and admissibility decisions."""

import numpy as np
import pytest

from scripts.cross_response import policy
from scripts.cross_response import rate_levels as rates
from tests.test_cross_response_strict import setup


def test_level_cost_constant_gradient_curvature():
    # (||[2,2]+[1,-3]d||^2 / 2 - 1)^2 = (3-4d+5d^2)^2 near zero
    q = rates.excess(np.array([[2.0, 1.0], [2.0, -3.0]]), 1.0)
    np.testing.assert_array_equal(q, [[9.0, -12.0], [-12.0, 46.0]])
    np.testing.assert_array_equal(
        rates.excess(np.array([[1.0, 2.0]]), 2.0), np.zeros_like(q)
    )
    with pytest.raises(ValueError):
        rates.excess(np.array([[1.0, 2.0]]), 0.0)
    with pytest.raises(ArithmeticError):
        rates.excess(np.array([[np.nan, 2.0]]), 1.0)


def test_retry_is_bounded_and_cannot_bypass_a_disagreement():
    assert rates.needed({"status": "excluded_in_matrix_problem"})
    assert not rates.needed({"status": "replayed_alternative"})
    assert not rates.needed({"status": "no_same_graph_repair"})
    with pytest.raises(ValueError, match="Ambiguous"):
        rates.needed({"status": "matrix_replay_disagreement"})
    with pytest.raises(ValueError, match="Unknown response guard"):
        rates._one({}, {}, [], {}, 3, "unchecked")
    with pytest.raises(ValueError, match="budget"):
        rates._one({}, {}, [], {}, rates.policy.LIMIT + 1)


def test_exact_seed_already_matches_levels_and_wrong_trigger():
    m, rows, ref, curves, pair, _ = setup()
    seed = policy._project(m, rows, curves, ref, pair)["model"]
    out = rates._one(m, seed, rows, pair, rates.policy.LIMIT)
    assert out["status"] == "already_preserved"
    assert out["diagnostics"]["evaluations"] == 0
    with pytest.raises(ValueError, match="Wrong failure"):
        rates._one(m, seed, rows, pair | {"on": pair["off"]}, 2)
    with pytest.raises(ValueError, match="Unqualified"):
        rates._one(m, m, rows, pair, 2)


@pytest.mark.parametrize("guards", ["original", "landmarks"])
def test_recover_level_loss_without_relaxing_companion(guards):
    # The pulse correction repairs the difference but adds a small trend error.
    m, rows, *_ = setup()

    def change(g, k):
        return rates.structure.bind(
            m, m["spec"], m["fit"]["parameters"] | {"g": g, "k": k}, "check"
        )

    model = change(0.28, 1.01)
    seed = change(-0.265, 1.0103)
    reference, _ = rates.audit.baseline(model, rows)
    witness = rates.measure.priorities(reference)[0]
    result = rates._one(model, seed, rows, witness, 16, guards)
    assert result["status"] == "replayed_alternative"
    assert result["initial"][1] > result["reference"][1]
    assert result["trial"][1] <= result["reference"][1] + rates.EPS
    assert result["check"]["eligible"]
    assert result["model"]["fit"]["parameters"]["j"] == model["fit"]["parameters"]["j"]
    assert result["check"]["max_abs_change"]["indicator"] == 0.0
    assert 0 < result["diagnostics"]["evaluations"] <= 16
