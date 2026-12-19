"""Controls for causal integration, prohibited sources, and role-only fitting."""

import numpy as np
import pytest

from scripts.forecast_all import reference
from scripts.graph_release import example, release


def test_response_to_ramp_on_an_irregular_grid():
    t = np.array([0, 1e-7, 0.3, 0.7, 1.9])
    z = reference._filters(t, t[:, None], 0.5)
    assert z.ravel() == pytest.approx((t + 0.5 * np.expm1(-t / 0.5))[1:], abs=1e-12)
    x = t.copy()
    x[-1] = 1e4
    z1 = reference._filters(t, x[:, None], 0.5)
    assert np.array_equal(z1[:-1], z[:-1])


def test_nested_selection_and_no_future_access(tmp_path):
    example.make(tmp_path)
    text, rows = release.packet(tmp_path / "public")
    scope = reference.roles(text, rows)
    fit = reference.fit(scope, rows)
    assert fit == reference.fit(scope, rows)
    event = example._event(8)
    curves = reference.predict(fit, event)
    assert curves["level"][0] == 2.0
    assert curves["level"][-1] > 2.0
    event["inputs"]["drive"][-1] += 1000
    changed = reference.predict(fit, event)
    assert changed["level"][:-1] == curves["level"][:-1]
    assert changed["level"][-1] != curves["level"][-1]
    with pytest.raises(ValueError, match="two fitting"):
        reference.fit(scope, rows[:1])


def test_explicit_ban_survives_numerical_continuation(tmp_path):
    example.make(tmp_path)
    text, rows = release.packet(tmp_path / "forbidden")
    scope = reference.roles(text, rows)
    assert "drive" not in scope["permitted"]["level"]
    model = reference.fit(scope, rows)
    a, b = example._event(1), example._event(3)
    assert reference.predict(model, a) == reference.predict(model, b)
    assert reference.roles(text + " Unknown condition.", rows)["basis"] == "starts_only"


def test_no_extrapolated_gain_for_constant_input():
    rows = [example._train(i) for i in range(3)]
    for r in rows:
        r["inputs"]["drive"] = [0.0] * len(r["time"])
    fit = reference.fit({"permitted": {"level": ["drive", "level"]}}, rows)
    assert "drive" in fit["design"]["constant"]
    assert reference.predict(fit, example._event(0)) == reference.predict(
        fit, example._event(5)
    )
