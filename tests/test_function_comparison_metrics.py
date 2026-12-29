"""No post-start outcomes or information about subsequent schedules enter a fit."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import metrics
from tests.test_function_revision_policy import prepared


def test_scale_and_starts_with_operational_fallback():
    example, _ = prepared(lambda x: x**5)
    data = example.data
    r = data.rows[2]
    q = inputs(r)
    start = q["initial"]["position"]
    t = q["time"]
    predicted = {"time": t, "targets": {"position": [start] * len(t)}, "fallback": True}
    forecast = {
        "curve": predicted,
        "issues": ["failure"],
        "served": "persistence",
        "supported": False,
    }
    event = {"forecast": forecast, "design": ids.content_hash(q)}
    rows = {"a": q}
    truth = {"a": r["targets"]}
    result = metrics.measure(data, rows, truth, {"a": event})
    variance = np.var(np.concatenate([x["targets"]["position"] for x in data.rows]))
    error = np.mean((np.array(r["targets"]["position"][1:]) - start) ** 2) / variance
    assert result["a"]["nmse"] == pytest.approx(error)
    assert result["a"]["fallback"]
    with pytest.raises(ValueError):
        metrics.measure(data, rows, {}, {"a": event})
    forecast["supported"] = True
    with pytest.raises(ValueError):
        metrics.measure(data, rows, truth, {"a": event})


def test_repeated_balancing_and_common_support():
    def pair(a, b):
        return {
            "first": {"nmse": a, "fallback": False},
            "second": {"nmse": b, "fallback": b > 3},
        }

    events = {"a": pair(0.2, 6), "b": pair(0.4, 2), "c": pair(0.6, 1)}
    old = metrics.repeated(events, ["c"])
    fresh = metrics.repeated(events, ["a", "b"])
    assert fresh["second"] == {"valid": False, "nmse": 4.0, "issued": 1, "requested": 2}
    total = metrics.effects({"i": old, "j": old}, {"i": fresh, "j": old})
    assert total["after"] == pytest.approx((2.15 + 0.8) / 2)
    assert total["event_counts"]["better"] == total["event_counts"]["worse"] == 1
    conditional = metrics.effects(
        {"i": old, "j": old}, {"i": fresh, "j": old}, valid_only=True
    )
    assert conditional["after"] == pytest.approx((0.3 + 0.8) / 2)
    assert conditional["event_counts"]["n"] == 3
    assert conditional["system_counts"]["better"] == 1
    with pytest.raises(ValueError):
        metrics.repeated(events, ["b", "b"])
    with pytest.raises(ValueError):
        metrics.effects({"i": old}, {"z": fresh})
