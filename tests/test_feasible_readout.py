"""The conditional readout fit uses simulated probes only as inequalities."""

from __future__ import annotations

import numpy as np
import pytest

from autoformalism.research.feasible_readout import Readout, _solve
from autoformalism.research.staged_fit_search import Search


def _engine(readout="a + abs(k) * y + b", rhs="v * u", *, fixed=None):
    spec = {
        "formula": {
            "parameters": {"a": -1.0, "k": -0.1, "v": 1.0},
            "equations": {"y": rhs, "d": readout},
            "initializers": {},
        },
        "graph": {
            "sources": {"y": ["u", "d"] if "d" in rhs else ["u"], "d": ["y", "b"]},
            "variable_types": {"y": "differential", "d": "algebraic"},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
    }
    rows = [
        {
            "trajectory_id": "train_0",
            "inputs": {"u": [1, 1, 1]},
            "time": [0, 1, 2],
            "covariates": {},
            "auxiliaries": {"b": [1, 1, 1]},
            "targets": {"y": [0, 1, 2], "d": [1, 3, 5]},
        }
    ]
    return Search(
        {"target_domains": {"y": "nonnegative", "d": "nonnegative"}},
        spec,
        rows,
        {"fixed": fixed or {}, "unused_inputs": []},
        100,
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_inequality_only_probes_and_recorded_loss(weighted):
    e = _engine()
    zero = e.rows[0].model_copy(update={"inputs": {"u": [0, 0, 0]}})
    records = [*e.records, e.model.record(zero)]
    fit = Readout(e, "d", records)
    assert fit.indices == [0, 1]
    weights = np.array([1, 2, 3], dtype=float) if weighted else np.ones(3)
    x = e.start.copy()
    values = e.model.run(records, x)
    fit.project(values, x, weights, np.array([1, 1, 1, 0, 0, 0]))
    # An inactive hypothetical constraint cannot alter the factual optimum.
    np.testing.assert_allclose(x, [0, 2, 1], atol=1e-11)
    fit.project(values, x, weights, np.array([1, 1, 1, 2, 2, 2]))
    # The counterfactual forces intercept a >= 1, so the fitted slope decreases.
    expected = 2 - np.sum(weights**2 * [0, 1, 2]) / np.sum(weights**2 * [0, 1, 4])
    np.testing.assert_allclose(x, [1, expected, 1], atol=1e-11)
    for (y, z), (yy, zz) in zip(values, e.model.run(records, x), strict=True):
        np.testing.assert_allclose(y, yy, atol=1e-12)
        np.testing.assert_array_equal(z, zz)
    assert fit.stats == {"attempts": 2, "failures": 0}


def test_magnitude_and_exclusive_intercept():
    e = _engine()
    e.obs[0] = [4, 3, 2]
    fit = Readout(e, "d", e.records)
    x = e.start.copy()
    fit.project(e.model.run(e.records, x), x, np.ones(3), np.zeros(3))
    np.testing.assert_allclose(x, [2, 0, 1], atol=1e-10)


@pytest.mark.parametrize(
    "readout",
    [
        "a*k*y+b",
        "y/(a+k)+b",
        "a + exp(k)*y+b",
        "abs(k+a)*y+b",
        "a + k**2*y+b",
        "a + (abs(k)+k)*y+b",
    ],
)
def test_reject_non_affine_terms(readout):
    e = _engine(readout)
    with pytest.raises(ValueError):
        Readout(e, "d", e.records)


def test_reject_shared_fixed_initial_and_revision_coefficients():
    for e in (_engine(rhs="v*u+a"), _engine(rhs="v*u+d"), _engine(fixed={"a": -1})):
        with pytest.raises(ValueError):
            Readout(e, "d", e.records)
    e = _engine()
    e.spec["revision"] = {"free": ["k"]}
    with pytest.raises(ValueError, match="exclusive"):
        Readout(e, "d", e.records)
    e.spec.pop("revision")
    e.formula["initializers"]["y"] = "k"
    with pytest.raises(ValueError, match="Shared"):
        Readout(e, "d", e.records)


def test_reject_observation_misalignment_and_nonfinite_trial():
    e = _engine()
    probe = e.rows[0].model_copy(update={"inputs": {"u": [0, 0, 0]}})
    with pytest.raises(ValueError, match="fitting records first"):
        Readout(e, "d", [e.model.record(probe), *e.records])
    fit = Readout(e, "d", e.records)
    x = e.start.copy()
    values = e.model.run(e.records, x)
    with pytest.raises(ValueError, match="rows"):
        fit.project(values, x, np.ones(4), np.zeros(3))
    with pytest.raises(ArithmeticError):
        fit.project(values, x, np.ones(3), np.full(3, np.nan))
    np.testing.assert_array_equal(x, e.start)
    assert fit.stats == {"attempts": 1, "failures": 1}


def test_two_active_faces_rank_loss_and_infeasibility():
    c = np.array([[1.0, 0], [-1, 1], [2, 1]])
    x = _solve(np.eye(2), np.zeros(2), c, np.array([1, 2, -1]))
    np.testing.assert_allclose(x, [1, 3])
    with pytest.raises(ArithmeticError, match="rank"):
        _solve(np.diag([1.0, 1e-12]), np.zeros(2), c, np.zeros(3))
    with pytest.raises(ArithmeticError):
        _solve(np.eye(1), np.zeros(1), np.array([[1.0], [-1.0]]), np.ones(2))
