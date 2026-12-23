"""Exact matching includes auxiliary histories, clocks, starts and context."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.ordered_assessment import design, exchange, simulate


def rows():
    d = simulate.design("matched")
    return [
        {
            "time": list(d.time),
            "inputs": {"x": x[0].tolist()},
            "auxiliaries": {"v": x[1].tolist()},
            "initial": {"z": 0.0},
            "covariates": {"c": 1.0},
        }
        for x in d.b
    ]


def test_whole_event_permutations_use_all_fixed_data():
    q = design.masks(rows(), "x")
    assert (
        q["permutations"]
        == q["history_permutations"]
        == exchange.Matches.build(simulate.design("matched")).size
    )
    assert q["current"] and q["history"]
    for key, name in [("initial", "z"), ("covariates", "c")]:
        r = rows()
        for i, item in enumerate(r):
            item[key][name] += 1e-15 * i
        assert design.masks(r, "x")["current"] == 0
    r = rows()
    for i, item in enumerate(r):
        item["auxiliaries"]["v"][1] += 1e-5 * i
    assert design.masks(r, "x")["permutations"] == 1


def test_different_clocks_and_extra_responses():
    x = rows()
    y = deepcopy(x)
    for r in y:
        r["time"] = list(np.linspace(0, 5, len(r["time"])))
    assert design.masks(x + y, "x")["current"] == 2 * design.masks(x, "x")["current"]
    x[0]["targets"] = {"z": [1]}
    with pytest.raises(ValueError):
        design.masks(x, "x")
    with pytest.raises(ValueError):
        design.masks(y, "z")
