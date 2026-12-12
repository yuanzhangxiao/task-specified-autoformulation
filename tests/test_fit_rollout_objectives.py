"""Fitting policies have common event budgets and only use fitting observations."""

import numpy as np
import pytest

from scripts import fit_rollout_objectives as fit


def row(i, y):
    return {
        "trajectory_id": f"train_{i:03d}",
        "targets": {"I": y},
        "time": list(range(len(y))),
        "inputs": {},
        "auxiliaries": {},
        "covariates": {},
    }


def spec():
    return {
        "graph": {
            "initializers": {"I": {"mode": "observed_initial", "channel": "I"}},
            "variable_types": {"I": "differential"},
            "sources": {"I": []},
        },
        "formula": {
            "equations": {"I": "a"},
            "parameters": {"a": 0.5},
            "initializers": {},
        },
    }


def test_weights_bounded_and_endpoint_minimum_keeps_baseline_mass():
    train = [row(0, [1] * 4), row(1, [5, 4, 6, 3]), row(2, [1, 2, 1, 1.001])]
    rows = fit.rollout._rows(train, "train")

    def weights(policy):
        return fit.multipliers(rows, ["I"], np.array([1.0]), policy).reshape(3, 4) ** 2

    for policy in fit.COMMON:
        assert weights(policy).mean() == pytest.approx(1)
    np.testing.assert_allclose(weights("extrema")[0], 1)
    np.testing.assert_allclose(weights("insulin_minimum")[1], [0.8, 0.8, 0.8, 1.6])
    np.testing.assert_allclose(weights("extrema")[1], [0.8, 0.8, 1.2, 1.2])
    assert weights("bounded")[2, 0] / weights("bounded")[0, 0] == pytest.approx(4)
    with pytest.raises(ValueError, match="Unknown"):
        weights("bad")


def test_caps_freeze_before_polish_and_reproduce_separate_run():
    train = [row(0, [2, 4, 6, 8]), row(1, [1, 3, 5, 7])]
    dual = fit.fit(spec(), train, "pooled", seed=100, limits=(2, 100))
    early = fit.fit(spec(), train, "pooled", seed=100, limits=(2,))
    for x, y in zip(dual["starts"], early["starts"], strict=True):
        assert x["2"] == y["2"]
        assert x["2"]["stop"] == "budget"
        assert x["100"]["parameters"]["a"] == pytest.approx(2)
        assert x["100"]["train_nmse"] < 1e-16
    with pytest.raises(ValueError, match="train trajectory"):
        fit.fit(
            spec(),
            [train[0] | {"trajectory_id": "val_000"}],
            "pooled",
            seed=1,
            limits=(2,),
        )


def test_infeasible_start_is_never_promoted():
    bad = spec()
    bad["formula"]["parameters"]["a"] = -10.0
    unavailable = fit.fit(bad, [row(0, [1, 2, 3])], "pooled", seed=1, limits=(1,))
    assert unavailable["selected"] == {"1": None}
    assert all(a["1"]["negative"] == 1 for a in unavailable["starts"])


def test_extra_budget_preserves_better_fine_grid_incumbent(monkeypatch):
    train = [row(0, [2, 4, 6, 8])]

    def coarse_improves(*args):
        return {
            "2": {"parameters": {"a": 2.0}, "objective": 0.02},
            "8": {"parameters": {"a": 1.95}, "objective": 0.01},
        }

    monkeypatch.setattr(fit, "_search", coarse_improves)
    result = fit.fit(spec(), train, "pooled", seed=1, limits=(2, 8))
    assert result["selected"]["8"] == {"start": 0, "cap": "2"}
