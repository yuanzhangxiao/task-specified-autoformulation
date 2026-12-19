"""Forecast-only selection must stay separate from the evaluation law."""

import numpy as np
import pytest

from scripts.graph_release import design_study as study


def test_independent_evaluation_of_known_choice():
    law = study.projection.Mixture(
        np.array([[0.0, 0.0], [0.0, 12.0]]), np.zeros(2), np.ones(2)
    )
    labels = np.array([False, True])
    selected = study.design.select(study._menu(law, 2), labels, seed=75)
    assert selected["choice"] == 1
    y, indices = study.design.draw(law, np.random.default_rng(733), 100)
    result = study._evaluate(law, labels, selected, y, labels[indices].astype(float))
    assert result["uniform"] == pytest.approx(0.125)
    assert result["choice"] == pytest.approx(result["all"])
    assert result["choice"] < 1e-9
    shifted = study._evaluate(
        law, labels, selected, y, 1.0 - labels[indices].astype(float)
    )
    assert shifted["choice"] > 0.99 and shifted["gain"] < 0.0
    with pytest.raises(ValueError):
        study._menu(law, 3)


def test_unavailable_comparison_counted_in_audit():
    rows = [{"status": "missing_comparison"}]
    assert study._summarize(rows)["active"] == 0
    summary = study._summarize(
        [*rows, {"status": "within_tolerance", "metric": {"gap": 0.005}}]
    )
    assert summary["active"] == 1 and summary["max_gap"] == 0.005
    assert sum(summary["counts"].values()) == 2
