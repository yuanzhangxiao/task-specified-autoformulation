"""Validate a successful common displacement and a failed numerical delivery."""

import numpy as np
import pytest

from scripts.boundary_portfolio import approve, forecast
from scripts.feedback_paths import integrate
from scripts.information_revision import serve
from tests.test_boundary_portfolio_approve import service
from tests.test_boundary_portfolio_derive import prior


def test_issued_curve_has_exact_start_and_analytical_movement():
    p, pt = prior()
    s = service(p, pt)
    updated, report = approve.attempt(p, s)
    t = p.data
    q = integrate.inputs(t.rows[0])
    assert forecast.answer(t, s, q) == serve.answer(t, s, q)
    value, bad = forecast.answer(t, updated, q)
    assert value["served"] == updated["primary"] and not bad
    k = report["boundary"]["decay"]
    d = report["boundary"]["offset"]
    role = t.brief.keys[report["boundary"]["target"]]
    times = np.asarray(q["time"]) - q["time"][0]
    movement = (
        (-d / k)
        * np.expm1(-k * times / t.data.info["duration"])
        * t.data.info["scale"][role]
    )
    observed = np.array(value["curve"]["targets"][role])
    assert observed[0] == q["initial"][role]
    assert np.allclose(
        observed - serve.answer(t, s, q)[0]["curve"]["targets"][role],
        movement,
        rtol=0,
        atol=1e-12,
    )
    with pytest.raises(ValueError):
        forecast.answer(t, updated, q | {"targets": {}})


def test_rejected_curve_has_zero_support_and_logged_fallback(monkeypatch):
    p, pt = prior()
    updated, _ = approve.attempt(p, service(p, pt))
    t = p.data
    q = integrate.inputs(t.rows[0])
    monkeypatch.setattr(forecast, "_amended", lambda *_: (None, ["mesh discrepancy"]))
    value, bad = forecast.answer(t, updated, q)
    assert bad == [{"id": updated["primary"], "issues": ["mesh discrepancy"]}]
    assert value["served"] == "persistence" and not value["supported"]
    assert value["curve"]["fallback"]
