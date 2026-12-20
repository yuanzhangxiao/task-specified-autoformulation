"""One decision uses whole training fits. No per-request omission gate."""

from __future__ import annotations

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.graph_family import choice


def test_internal_partition_can_change_policy_but_never_the_fitting_rows():
    keys = ("a", "b", "c")
    fitted = dict(zip(keys, [1, 0.01, 0.02], strict=True))
    assert choice.rank(fitted, {}, keys)["selected"] == "b"
    nested = {
        "first": {"a": 0.1, "b": 0.7, "c": 0.2},
        "second": {"a": 0.4, "b": 0.05, "c": 0.3},
    }
    rule = choice.rank(fitted, nested, keys)
    assert rule["selected"] == "c" and rule["retained"] == ["c", "b"]
    assert rule["by_design"] == {"first": "a", "second": "b"}
    assert rule["worst_mean"]["c"] == 0.3
    nested["second"]["c"] = None
    assert choice.rank(fitted, nested, keys)["selected"] == "a"
    nested["first"] = dict.fromkeys(keys, None)
    assert not choice.rank(fitted, nested, keys)["used_internal"]
    with pytest.raises(ValueError):
        choice.rank(fitted, nested, ("d",))
    with pytest.raises(ValueError):
        choice.rank(dict.fromkeys(keys, None), {}, keys)


def test_request_changes_no_choice(tmp_path, monkeypatch):
    path = tmp_path / "choice.json"
    k = "fixed_budget"
    decision = sealed_write(
        path,
        {
            "choices": {k: {"selected": "stable"}},
            "models": {k: {"stable": {"x": 5.0}, "other": {"x": 7.0}}},
        },
    )
    monkeypatch.setattr(choice.predict, "forecast", lambda g, r: g["x"] + r["input"])
    res = choice.forecast(decision, [{"input": -10}, {"input": 0}, {"input": 90}])
    assert res["predictions"] == [-5, 5, 95] and res["choice"] == "stable"
    decision["choices"][k]["selected"] = "other"
    with pytest.raises(ValueError, match="Changed"):
        choice.forecast(decision, [{"input": 0}])
