"""Compare one-lag hold bounds with optimization and explicit analytic solutions."""

from fractions import Fraction
from random import Random

import numpy as np
import pytest
from scipy.optimize import linprog

from autoformalism.research.memory_turn_capacity import (
    _one_turn_bound,
    one_lag_turn_capacity,
)


def event(y, *, name="train_a", **inputs):
    return {
        "id": name,
        "time": list(range(len(y))),
        "targets": {"y": y},
        "supplied": inputs,
    }


def assess(*events, **options):
    return one_lag_turn_capacity(
        events,
        "y",
        **(
            {
                "supplied_names": list(events[0]["supplied"]),
                "interpolation": "continuous_piecewise_linear",
                "exact_observations": True,
            }
            | options
        ),
    )


def lp_distance(y):
    """Independent bounded regression onto each signed split cone."""
    n = len(y)
    x = np.eye(n)
    err_col = -np.ones((n, 1))
    data = np.vstack([np.c_[x, err_col], np.c_[-x, err_col]])
    rhs = np.r_[y, -np.asarray(y), np.zeros(n - 1)]
    scores = []
    for k in range(n):
        changes = np.diff(x, axis=0)
        changes[:k] *= -1  # peak: nonnegative change before k, nonpositive after
        for sign in (-1, 1):
            mat = np.vstack([data, np.c_[sign * changes, np.zeros(n - 1)]])
            fit = linprog(
                np.r_[np.zeros(n), 1],
                A_ub=mat,
                b_ub=rhs,
                bounds=[(None, None)] * n + [(0, None)],
            )
            assert fit.success
            scores.append(fit.fun)
    return min(scores)


def test_one_turn_uniform_bound_agrees_with_separate_optimization():
    rng = Random(41)
    for n in (2, 4, 6, 9):
        for _ in range(3):
            y = [rng.randrange(-4, 5) for _ in range(n)]
            bound, _ = _one_turn_bound(tuple(map(Fraction, y)))
            assert float(bound) == pytest.approx(lp_distance(y), abs=1e-9)


def test_multiple_reversals_on_one_hold_bound_uniform_error_only():
    r = assess(event([0, 3, 0, 3], u=[1] * 4), min_uniform_error=1.4)
    assert r["max_error_lower_bound"] == 1.5
    assert r["holds_examined"] == r["material_holds"] == 1
    assert r["drivers"]["u"] == {
        "strict_turns_impossible": False,
        "status": "no_certificate",
        "proof": None,
        "uniform_error_lower_bound": 1.5,
    }
    assert (
        assess(event([0, 3, 0, 3], u=[1] * 4), min_uniform_error=1.5)["material_holds"]
        == 0
    )


def test_only_driver_that_stays_constant_has_opposed_turns_proof():
    # Other inputs jump between holds using a one-interval linear ramp.
    row = event([0, 6, 1, 1, -2, 3], held=[1] * 6, moves=[2] * 3 + [4] * 3)
    r = assess(row, min_uniform_error=1)
    assert r["max_error_lower_bound"] == 0.0  # each separate hold has just one turn
    held, moves = r["drivers"]["held"], r["drivers"]["moves"]
    assert held["strict_turns_impossible"] is True
    assert held["uniform_error_lower_bound"] == 1.5
    proof = held["proof"]
    assert proof["peak"]["rise"]["indices"] == [0, 1]
    assert proof["valley"]["fall"]["indices"] == [3, 4]
    assert proof["constant_indices"] == [0, 5]
    assert moves["status"] == "no_certificate"
    assert moves["uniform_error_lower_bound"] == 0.0
    # Omitting the smaller registered turn removes a joint sign contradiction.
    assert assess(row, min_uniform_error=1.5)["drivers"]["held"]["proof"] is None


def test_equal_values_at_both_holds_do_not_imply_constant_driver_between():
    y = [0, 6, 1, 0, 1, -2, 3]
    r = assess(event(y, u=[0, 0, 0, 5, 0, 0, 0]))
    assert r["drivers"]["u"]["strict_turns_impossible"] is False


def test_do_not_join_opposite_turns_from_different_events_and_unknown_contract():
    a = event([0, 1, 0], u=[1] * 3)
    b = event([1, 0, 1], name="train_b", u=[1] * 3)
    assert assess(a, b) == assess(b, a)
    assert assess(a, b)["drivers"]["u"]["proof"] is None
    for options in ({"interpolation": "unspecified"}, {"exact_observations": False}):
        r = assess(a, b, **options)
        assert r["status"] == "assumptions_unverified"
        assert r["drivers"]["u"]["strict_turns_impossible"] is None
        assert r["max_error_lower_bound"] is None
    with pytest.raises(ValueError, match="train_"):
        assess(a | {"id": "val_000"})


@pytest.mark.parametrize("slope", [-1.0, -0.7, 0.0, 0.7])
def test_actual_single_lag_solution_has_no_material_extra_turn(slope):
    # y'(0)>0, y''=slope*y' - exp(-t), z=exp(-t); includes equal exponents.
    t = np.arange(101) / 10
    if slope == -1:
        y = t * np.exp(-t)
    elif slope == 0:
        y = 1 - np.exp(-t)
    else:
        y = (np.exp(slope * t) - np.exp(-t)) / (1 + slope)
    r = assess(event(y, u=[0] * len(y)))  # the shape bound uses only time order
    assert r["max_error_lower_bound"] == 0
