"""Check the Autoformalism backward extinction ODE independently of outcomes."""

import json

import numpy as np
import pytest

from scripts import deg_ode_founder as founder


def test_neutral_and_pure_death():
    critical = np.full((2, 50), 0.1)
    assert founder.backward(critical) == pytest.approx(5 / 6, abs=1e-10)
    critical[0] = 0
    assert founder.backward(critical) == pytest.approx(1 - np.exp(-5), abs=1e-10)


def test_calendar_order_and_moment_match():
    model = founder.study.ASSAY[0]
    birth, death = schedule = founder.rates(model, 10)
    net = birth - death
    cap, g, _, noise, s = founder.d2.coefficients(model, founder.SCHEME, 10).T
    mean = np.minimum(1 + g, cap / np.r_[model.initial, cap[:-1]] * (1 + s))
    np.testing.assert_allclose(mean, np.exp(net))
    np.testing.assert_allclose((birth + death) * mean * np.expm1(net) / net, noise)
    # Independent integrating factor for reciprocal survival from a single founder.
    discount = np.exp(-np.r_[0, np.cumsum(net)])
    integral = np.sum(birth * discount[:-1] * (-np.expm1(-net)) / net)
    expected = 1 - 1 / (discount[-1] + integral)
    assert founder.backward(schedule) == pytest.approx(expected, abs=1e-10)
    assert founder.backward(schedule[:, ::-1]) != pytest.approx(expected, abs=1e-10)


def test_failure_modes():
    with pytest.raises(ValueError, match="recurrent"):
        founder.rates(founder.sim.SHIFT, 1)
    for v in (np.empty((2, 0)), np.ones((1, 4)), np.array([[1], [-1]])):
        with pytest.raises(ValueError, match="nonnegative"):
            founder.backward(v)


def test_lock_before_scoring_and_resume(monkeypatch, tmp_path):
    out = tmp_path / "results"
    metrics = tmp_path / "metrics.json"
    with pytest.raises(FileNotFoundError):
        founder.run(out, metrics)
    assert (out / "locked.json").exists()
    monkeypatch.setattr(founder, "forecast", lambda _: pytest.fail("recomputed"))
    raw = {
        case.name: {
            str(age): {"n": 500, "interval": [0, 1], "probability": 0.5}
            for age in founder.AGES
        }
        for case in founder.study.ASSAY
    }
    d2 = {
        name: {k: dict(v, n=2048) for k, v in ages.items()}
        for name, ages in raw.items()
    }
    metrics.write_text(
        json.dumps(
            {"projection": founder.SCHEME, "founder_reference": raw, "founder": d2}
        )
    )
    result = founder.run(out, metrics)
    assert result == founder.run(out, metrics)
    metrics.write_text("{}")
    with pytest.raises(ValueError, match="Conflicting run"):
        founder.run(out, metrics)
