"""Decision guarantees involve forecast distributions, with no observed labels."""

import numpy as np
import pytest

from scripts.graph_release import design as d


def law(x):
    return d.projection.Mixture(
        np.array(x, dtype=float).reshape(-1, 1), np.zeros(len(x)), np.ones(len(x))
    )


def test_large_gap_uses_no_simulation():
    choices = [law([0, 0]), law([0, 10]), law([0, 0.1])]
    labels = np.array([False, True])
    r = d.select(choices, labels, seed=19)
    assert r["choice"] == 1 and sum(r["work"]) == 0 and r["regret_bound"] == 0.0
    assert d.select(choices[:1], labels, seed=20)["regret_bound"] == 0.0
    assert d.select(choices, ~labels, seed=7)["choice"] == 1
    assert d.select(choices, np.ones(2, bool), seed=19)["choice"] is None


def test_adaptive_budget_and_predictive_risk():
    laws = [
        law(x)
        for x in ([1.0, 3.0, 1.0, 3.0], [0.0, 0.1, 1.0, 1.1], [0.0, 0.1, 1.12, 1.2])
    ]
    labels = np.array([False, False, True, True])
    r = d.select(laws, labels, seed=20)
    assert r["choice"] != 0 and r["work"][0] == 0
    assert sum(r["work"]) > 0 and r["regret_bound"] <= 0.01
    assert d.select(laws, labels, seed=20) == r
    s = d.select(laws, labels, seed=20, budget=d.Budget(steps=()))
    assert s["status"] == "budget" and s["regret_bound"] >= r["regret_bound"]
    p = d.probabilities(laws[0], labels, np.array([[1], [6], [0]]))
    assert np.allclose(p, 0.5)
    with pytest.raises(ValueError):
        d.select([*laws, law([1.0, 2.0])], labels, seed=111)
    with pytest.raises(ValueError):
        d.Budget(steps=(2, 1))
    with pytest.raises(ValueError):
        d.probabilities(laws[0], labels, np.array([[np.nan]]))
