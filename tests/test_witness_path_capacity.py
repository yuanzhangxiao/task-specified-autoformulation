"""Check the reversal, fixed-rate minimax and training boundaries independently."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from autoformalism.research import witness_path_capacity as audit
from autoformalism.research.witness_term_nomination import nominate_terms
from tests.test_witness_contrast_curve import rectangle


def _case():
    rows = rectangle()
    nom = nominate_terms(rows, "y", ["a", "b"])
    return rows, nom["selected"], nom["witnesses"][0]


def test_two_paths_can_realize_two_extrema_that_neither_path_can_recover():
    rows, term, w = _case()
    result = audit.capacity_audit(rows, "y", term, w, 0, 1)
    control, memory, joint = (result["paths"][k] for k in ("direct", "memory", "joint"))
    for fit in (control, memory):
        assert fit["reversal_possible"] is False
        assert fit["contrast_error_floor"] >= 1
    assert joint["reversal_possible"] and joint["minimax_reversal_reproduced"]
    assert joint["contrast_error_floor"] < 1e-10
    assert joint["minimax_at_extrema"] == pytest.approx([-2, 1], abs=1e-10)
    assert joint["sign_gains"] == pytest.approx(joint["attaining_gains"])
    actual = audit.fitted_reversal(
        rows, "y", w, {r["id"]: r["targets"]["y"] for r in rows}
    )
    assert actual["reversal_reproduced"] and actual["max_contrast_error"] == 0
    flat = audit.fitted_reversal(rows, "y", w, {r["id"]: [4, 4, 4] for r in rows})
    assert flat["reversal_reproduced"] is False
    assert flat["contrast_error_at_extrema"] == [2, 1]


def test_dual_error_lower_bound_replays_for_two_arbitrary_response_columns():
    rows, _, w = _case()
    context = audit.prepare_contrast(rows, "y", w)
    rng = np.random.default_rng(54)
    x = rng.normal(size=(20, 2))
    context.observed = rng.normal(size=len(x))
    context.time = np.arange(len(x), dtype=float)
    context.extrema = (
        int(np.argmin(context.observed)),
        int(np.argmax(context.observed)),
    )
    result = audit._profile(context, x)
    support = result["support"]
    weights = [Fraction(r["multiplier_exact"]) for r in support]
    for j in range(2):
        assert (
            sum(
                v * Fraction(r["signed_response"][j])
                for r, v in zip(support, weights, strict=True)
            )
            == 0
        )
    assert all(v >= 0 for v in weights)
    assert sum(v for r, v in zip(support, weights, strict=True) if r["error_row"]) == 1
    projection = sum(
        -v * Fraction(r["rhs"]) for r, v in zip(support, weights, strict=True)
    )
    error = np.max(abs(context.observed - x @ result["attaining_gains"]))
    assert error == pytest.approx(float(projection), abs=1e-10)
    assert result["duality_gap"] < 1e-10


def test_no_observed_reversal_and_uncancelled_forcing_and_unseen_events():
    rows, _, w = _case()
    bad = deepcopy(rows)
    bad[-1]["supplied"]["a"][-1] = 3
    with pytest.raises(ValueError, match="history does not cancel"):
        audit.prepare_contrast(bad, "y", w)
    with pytest.raises(ValueError, match="training events"):
        audit.prepare_contrast([*rows, rows[0] | {"id": "val_0"}], "y", w)
    rows[-1]["targets"]["y"][-1] = 15
    w = nominate_terms(rows, "y", ["a", "b"])["witnesses"][0]
    c = audit.prepare_contrast(rows, "y", w)
    f = audit.realized(c, {r["id"]: r["targets"]["y"] for r in rows})
    assert f["reversal_reproduced"] is None
    with pytest.raises(ValueError, match="complete finite"):
        audit.realized(c, {r["id"]: [1] for r in rows})


def test_zero_and_proportional_underdetermined_paths():
    rows, _, w = _case()
    c = audit.prepare_contrast(rows, "y", w)
    zeros = audit._profile(c, np.zeros((3, 2)))
    assert zeros["reversal_possible"] is False and zeros["dual_lower_bound"] == 2
    x = np.array([[0.0, 0.0], [1, 2], [-4, -8]])
    fit = audit._profile(c, x)
    assert fit["reversal_possible"] and fit["contrast_error_floor"] == pytest.approx(
        0.4
    )
    np.testing.assert_allclose(x @ fit["sign_gains"], [0, 0.5, -2])


def test_positive_design_at_observed_extrema_can_be_ill_conditioned():
    rows, _, w = _case()
    c = audit.prepare_contrast(rows, "y", w)
    x = np.array([[0.0, 0.0], [1, 1], [1, np.nextafter(1.0, 2.0)]])
    assert audit._possible(c, x) == (None, None)


def test_half_amplitudes_force_large_error_at_another_knot():
    rows, _, w = _case()
    c = audit.prepare_contrast(rows, "y", w)
    c.time = np.arange(4, dtype=float)
    c.observed = np.array([0.0, 1.0, -1.0, 0.0])
    c.extrema = (2, 1)
    x = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.125], [0.0, 1.0]])
    # beta1+beta2 >= 1/2 and beta1+1.125*beta2 <= -1/2 imply beta2 <= -8.
    # At time 3 the entire contrast is beta2, versus an observed zero.
    free = audit._profile(c, x)
    guided = audit._profile(c, x, guided=True)
    assert free["contrast_error_floor"] < 1
    assert guided["status"] == "verified" and guided["worst_time"] == 3
    assert guided["dual_lower_bound"] == pytest.approx(8)
    assert guided["contrast_error_floor"] == pytest.approx(8)
    assert guided["minimax_reversal_reproduced"]
    assert sum(r["error_row"] for r in guided["support"]) == 1
    assert audit._profile(c, x[:, [0]], guided=True)["status"] == "unavailable"
