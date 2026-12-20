"""Test sharp bounds for exact affine and polynomial input-output relations."""

import numpy as np
import pytest

from scripts.graph_diagnosis.history import history_bound
from scripts.orion_feedback.data import Event


def runs(order=2):
    return [
        Event(np.arange(4.0), a * np.arange(4.0), (a * np.arange(4.0)) ** order)
        for a in (-2.0, -1.0, 0.0, 1.0, 2.0)
    ]


def test_quadratic_is_necessary_and_affine_floor_is_attained():
    data = runs()
    result = history_bound(data)
    mse = np.var(np.arange(-2.0, 3.0) ** 2) * np.mean(np.arange(1.0, 4.0) ** 4)
    a, b, c = result["bounds"]
    assert a["mse"] == pytest.approx(mse)
    assert a["nmse"] == pytest.approx(mse / np.var([d.y for d in data]))
    assert not b["nonzero"] and not c["nonzero"]
    assert history_bound(data[::-1]) == result
    assert result["rank_changes"] == [{"first_knot": 1, "ranks": [2, 3, 4]}]
    assert history_bound(runs(3))["bounds"][1]["nonzero"]
    assert not history_bound(runs(1))["bounds"][0]["nonzero"]


def test_prefix_cannot_rely_on_disambiguating_future_command():
    ea, eb = runs()[:2]
    ea.u[1] = eb.u[1]
    a = history_bound([ea, eb])["bounds"][0]
    assert a["nonzero"] and a["max_error_minimum"] == pytest.approx(1.5)
    ea.u[1] = np.nextafter(ea.u[1], 0.0)
    assert not history_bound([ea, eb])["bounds"][0]["nonzero"]


def test_initial_value_is_available_and_degree_is_about_observations():
    data = runs(1)
    for i, e in enumerate(data):
        e.u.fill(0)
        e.y[:] = 2 ** np.arange(4.0) * (i + 1)
    assert not history_bound(data)["bounds"][0]["nonzero"]
    for e in data:
        e.y.fill(7.0)
    assert history_bound(data)["bounds"][0]["nmse"] is None
    data[0].t[-1] += 1
    with pytest.raises(ValueError, match="aligned"):
        history_bound(data)
    with pytest.raises(ValueError):
        history_bound(runs(), 5)
