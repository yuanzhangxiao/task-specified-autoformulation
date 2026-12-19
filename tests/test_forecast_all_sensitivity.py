"""Guard against false empirical conclusions from input-sensitivity probes."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.forecast_all import sensitivity


def example():
    e = {
        "time": [0.0, 1.0, 2.0],
        "initial": {"y": 0.0},
        "inputs": {"x": [1.0, 1.0, 2.0], "u": [0.0, 1.0, 0.0]},
        "auxiliaries": {"a": [0.0, 0.0, 1.0]},
        "covariates": {"b": 5.0},
    }
    design = {
        "signals": {
            "u": {"range": [0.0, 1.0], "role": "inputs"},
            "x": {"range": [1.0, 1.0], "role": "inputs"},
            "a": {"range": [0.0, 0.0], "role": "auxiliaries"},
        }
    }
    return e, design


def test_only_new_external_variation_is_probed():
    e, d = example()
    before = deepcopy(e)
    altered = sensitivity.altered(d, e)
    assert list(altered) == ["x"]
    assert e == before
    assert altered["x"] == e | {"inputs": e["inputs"] | {"x": [1.0] * 3}}
    with pytest.raises(ValueError, match="Only prediction"):
        sensitivity.altered(d, e | {"targets": {}})
    with pytest.raises(ValueError, match="mismatch"):
        sensitivity.difference([0, 1], {"y": [1.0]}, {"y": [0.0, 1.0]})


def test_compare_only_same_model_even_if_probe_fails(monkeypatch):
    e, d = example()
    ctx = {"fit": {"coverage": d}}
    ref = sensitivity.altered(d, e)["x"]

    def issue(_ctx, event):
        y = {"y": [1.0 - v for v in event["inputs"]["x"]]}
        return {
            "design": content_hash(event),
            "method": "first",
            "support": {"unvaried_in_training": ["x", "a"] if e == event else ["a"]},
            "attempts": {"first": {"status": "forecast", "predicted": y}},
        }

    first = issue(ctx, e)
    other = issue(ctx, ref)
    monkeypatch.setattr(sensitivity.issue, "forecast", issue)
    [case] = sensitivity.probe(ctx, {"1": e, "2": ref}, [first, other])
    assert case["matched_omissions"] == ["2"]
    assert case["changes"]["y"]["time"] == 2.0
    assert case["changes"]["y"]["signed_change"] == -1.0
    assert not case["changes"]["y"]["same_samples"]
    alt = {
        "method": "second",
        "attempts": {
            "first": {"status": "failed", "reason": "stop"},
            "second": {"status": "forecast", "predicted": {"y": [0.0, 0.0, 0.0]}},
        },
    }
    monkeypatch.setattr(sensitivity.issue, "forecast", lambda *_: alt)
    [case] = sensitivity.probe(ctx, {"1": e}, [first])
    assert case["status"] == "failed" and "changes" not in case
    assert case["matched_omissions"] == []
    with pytest.raises(ValueError, match="Counterpart"):
        sensitivity.probe(ctx, {"1": e, "2": ref}, [first, other])
