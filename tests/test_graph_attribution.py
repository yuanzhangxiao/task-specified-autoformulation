"""The arithmetic of a graph on its own path differs from a path deletion."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import graph_attribution as effects
from scripts.closed_response import dynamics
from tests.test_closed_response_dynamics import law


def pulse():
    g, p, e = law()
    coeffs = {k: float(v) for (k, _, _), v in zip(dynamics.names(g), p, strict=True)}
    return {"graph": g, "coefficients": coeffs}, e


def test_terms_sum_and_net_effect_includes_feedback():
    m, e = pulse()
    r = effects.decompose(m, e)
    y = r["curves"]["intact"]["q"]
    np.testing.assert_allclose(np.sum(list(r["parts"].values()), axis=0), y, atol=1e-7)
    assert r["reconstruction_sd"] < 1e-7
    measured = dynamics.simulate(m, [e])[0]
    np.testing.assert_allclose(measured["q"], y, atol=1e-5)
    for name, knobs in [("input0", ["drive0_1"]), ("rise", ["rise", "rise_by_level"])]:
        n = deepcopy(m)
        for k in knobs:
            n["coefficients"][k] = 0.0
        ref = dynamics.simulate(n, [e])[0]
        np.testing.assert_allclose(r["curves"][name]["q"], ref["q"], atol=1e-5)
        assert np.max(abs((y - np.asarray(r["parts"][name])) - ref["q"])) > 1e-5


def test_unexcited_port_and_unsupported_signal():
    m, e = pulse()
    e["inputs"]["w"] = [10.0] * len(e["time"])
    r = effects.decompose(m, e)
    assert r["curves"]["input0"] == r["curves"]["intact"]
    assert all(z == 0.0 for z in r["parts"]["input0"])
    with pytest.raises(ValueError):
        effects.decompose(m, {**e, "targets": {"q": []}})


def test_reject_inconsistent_formula(monkeypatch):
    m, e = pulse()
    inner = effects._sources
    monkeypatch.setattr(effects, "_sources", lambda *a: inner(*a) + 0.3)
    with pytest.raises(ArithmeticError, match="sum"):
        effects.decompose(m, e)
