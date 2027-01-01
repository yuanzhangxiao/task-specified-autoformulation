"""Check adaptive replay and enforce that a missing realization remains explicit."""

import pytest

from scripts.information_revision import adaptive_audit as review
from scripts.information_revision import resolution
from tests.test_integrated_revision_resolution import fixture


def test_adaptive_agrees_and_does_not_refit(monkeypatch):
    problem, seed = fixture()
    t = problem.data
    point = {"model": seed.model, "addition": None, "result": resolution.at(t, seed, 4)}
    row = review.inspect(t, point)
    assert row["status"] == "checked" and row["trajectories"] == len(t.rows)
    assert row["factor"] == 4 and row["max_abs_sd"] < 0.01 and row["rms_sd"] < 0.001
    assert abs(row["delta"]) < 0.001
    assert not row["grid_violations"]
    assert review.inspect(t, None)["status"] == "no_ode"
    assert (
        review.inspect(t, point | {"addition": {"untrusted": True}})["status"]
        == "outside_scalar_grammar"
    )

    def fail(*args):
        raise ArithmeticError("not integrated")

    monkeypatch.setattr(review.reintegrate, "predict", fail)
    assert review.inspect(t, point)["status"] == "adaptive_failure"
    point["result"]["loss"] += 0.001
    with pytest.raises(ValueError, match="RK replay"):
        review.inspect(t, point)
