"""A failed proposal must never be revived solely by interpolation."""

import numpy as np
import pytest

from scripts import protected_step as p


@pytest.mark.parametrize(
    "cut,count,solution", [(0.0, 8, None), (0.6, 5, 0.59375), (0.13, 7, 0.125)]
)
def test_backtrack(cut, count, solution):
    tested = []

    def check(x):
        tested.append(x)
        return x <= cut

    p.fractions(check)
    assert len(tested) == len(set(tested)) == count
    assert max([q for q in tested if q <= cut], default=None) == solution


def test_already_approved_is_fixed(tmp_path):
    decision = {"choices": {"x": "valid"}}
    assert p.explore(tmp_path, decision, None, "fixed", "x") == ("valid", {}, {})


def test_only_passing_points_are_eligible(tmp_path, monkeypatch):
    class Dummy:
        point = np.zeros(1)
        graph = None
        bounds = np.array([[-2.0], [2.0]])

        def report(self, z):
            return {"stage": {"nmse": 1.0 - z[0]}}

        def model(self, z):
            return {"coefficient": float(z[0])}

    data = {
        "choices": {"peaks": "base"},
        "contract": {"driver": {"driver": "x"}},
        "trials": {
            "base": {"report": {}},
            "peaks-4": {"model": {"coefficients": [1.0]}},
        },
    }
    monkeypatch.setattr(p.revision.dynamics, "vector", lambda g, x: np.array(x))
    monkeypatch.setattr(
        p.revision,
        "evaluate",
        lambda before, after, driver: {
            "accept": bool(after["stage"]["nmse"] >= 0.4),
            "relative_changes": [float(after["stage"]["nmse"] - 1.0)],
        },
    )
    result = p.explore(tmp_path, data, Dummy(), "seed", "peaks")
    key, tried, copies = result
    assert len(tried) == 5 and list(copies) == [key]
    assert copies[key]["model"]["coefficient"] == 0.59375
    assert p.explore(tmp_path, data, Dummy(), "seed", "peaks") == result
