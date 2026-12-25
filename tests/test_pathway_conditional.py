"""Cross-event conditional assessment and separation of fitting from scoring."""

import numpy as np
import pytest

from scripts.pathway_assessment.conditional import (
    Panel,
    _scores,
    _waves,
    fit,
    fold,
    reconstruct,
)


def _panel():
    t = np.linspace(0, 10, 25)
    u = np.array([np.abs(np.sin(t + i)) + 0.2 for i in range(6)])
    x = np.array([1 + i / 2 + 0.4 * np.cos(0.5 * t + i) for i in range(6)])
    p = Panel(t, {"x": x, "u": u, "constant": np.ones_like(x)}, x * 0, "u")
    z = _waves(p, "u", np.array([1.6]), float(np.median(u[:, 0]))).reshape(6, -1)
    p.response[:, 1:] = x[:, 1:] / (x[:, 1:] + 1.1) * (0.5 + 2 * z)
    return p


def test_grid_matches_orthogonal_projection():
    rng = np.random.default_rng(923)
    f = np.column_stack((rng.normal(size=(72, 8)), np.ones(72)))
    q, y = rng.uniform(size=(72, 7)), rng.normal(size=72)
    scores = _scores(q, f, y)
    for (i, j), value in np.ndenumerate(scores):
        matrix = np.column_stack((q[:, j], q[:, j] * f[:, i]))
        coef = np.linalg.lstsq(matrix, y, rcond=None)[0]
        assert value == pytest.approx(np.sum((y - matrix @ coef) ** 2), abs=1e-9)


def test_measured_arguments_compete_without_names():
    p = _panel()
    fits = fit(p, size=17)
    lag = fits["regulator_history"]
    assert lag.gate == "x" and lag.tau == pytest.approx(1.6, rel=0.02)
    assert lag.half == pytest.approx(1.1, rel=0.02)
    assert lag.train_mse < fits["current"].train_mse / 100
    assert lag.train_mse < fits["other_history"].train_mse / 100
    assert np.mean((reconstruct(p, lag) - p.response[:, 1:]) ** 2) == pytest.approx(
        lag.train_mse
    )
    other = Panel(p.times, {"v": p.signals["x"], "j": p.signals["u"]}, p.response, "j")
    renamed = fit(other, size=17)["regulator_history"]
    assert renamed.gate == "v" and renamed.tau == lag.tau


def test_omitted_values_cannot_affect_fit():
    p = _panel()
    first = fold(p, 0, size=9)
    p.response[0] += 1e6
    changed = fold(p, 0, size=9)
    for key in first:
        assert first[key]["law"] == changed[key]["law"]
        assert first[key]["predicted"] == changed[key]["predicted"]
        assert changed[key]["mse"] > 1e10
    p.signals["u"][0] += 1000
    p.signals["x"][0] *= 0.5
    new = fold(p, 0, size=9)
    assert all(new[k]["law"] == first[k]["law"] for k in first)
    assert (
        new["regulator_history"]["predicted"] != first["regulator_history"]["predicted"]
    )


def test_reject_bad_clocks_or_uninformative_driver():
    p = _panel()
    with pytest.raises(ValueError, match="clock"):
        Panel(p.times[::-1], p.signals, p.response, "u")
    with pytest.raises(ValueError, match="regulator"):
        fit(Panel(p.times, p.signals, p.response, "constant"))
    with pytest.raises(ValueError, match="event"):
        fold(p, 13)
