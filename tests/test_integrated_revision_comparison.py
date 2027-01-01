"""Arithmetic checks including unchanged curves with a large common bias."""

from copy import deepcopy

import pytest

from scripts.information_revision import comparison as c


def study():
    truth = {
        "a": [[9.0, 0.0, 0.0] for i in range(4)],
        "b": [[10.0, 0.0, 0.0] for i in range(4)],
    }
    values = {}
    for i in range(4):
        targets = deepcopy({"a": [9.0, 2.0 * i, 2.0 * i], "b": [10.0, 2.0, 2.0]})
        values[str(i)] = {
            "forecast": {"curve": {"time": [0, 1, 4], "targets": targets}}
        }
    return values, truth, {"a": 4.0, "b": 1.0}


def test_scores_and_crosses():
    assert c.variances([{"targets": {"a": [0.0, 1.0]}}, {"targets": {"a": [2.0]}}]) == {
        "a": 2 / 3
    }
    v = c.scores(*study())
    assert v["nmse"] == 3.75
    assert v["effects"]["A"]["nmse"] == 2
    assert v["effects"]["B"]["nmse"] == 0.5
    assert v["events"]["2"]["targets"] == {"a": 4.0, "b": 4.0}
    assert (
        c.aggregate({"case": {"m.s0": v, "m.s1": v | {"nmse": 2.25}}})["case"]["m"][
            "nmse"
        ]
        == 3.0
    )


def test_fail_closed():
    a, b, d = study()
    with pytest.raises(ValueError):
        c.variances([{"targets": {"a": [0.0, 0.0]}}])
    with pytest.raises(ValueError):
        c.scores({"0": a["0"]}, b, d)
    a["0"]["forecast"]["curve"]["targets"]["b"][0] = 7
    with pytest.raises(ValueError):
        c.scores(a, b, d)
    with pytest.raises(ValueError):
        c.counts([4], [1, 2])
    with pytest.raises(ValueError):
        c.sensitivity({"x": 1}, {"x": 2}, {"x": 1})


def test_ties_and_family_dependence():
    result = c.counts([1 + 1e-12, 2, 3, 4], [1, 2, 1, 10])
    assert (
        result["positive"],
        result["tie"],
        result["loss"],
        result["material_loss"],
    ) == (2, 2, 1, 1)
    grouping = {"p": 1, "q": 1, "r": 2}
    values = {"p": 0, "q": 2, "r": 4}
    zero = dict.fromkeys(values, 0)
    s = c.sensitivity(values, zero, grouping)
    assert s["mean"] == 2 and s["interval"] == [1.0, 4.0]
    assert list(s["omit_family"].values()) == [4.0, 1.0]
    assert s["relative_interval"] is None
    assert s == c.sensitivity(dict(reversed(list(values.items()))), zero, grouping)
