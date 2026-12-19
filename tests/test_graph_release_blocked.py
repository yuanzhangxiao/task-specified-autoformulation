"""The blocked score really does remove complete events at fixed rates."""

import numpy as np
import pytest

from scripts.graph_release import blocked as b


def test_downdate_against_independent_least_squares():
    rng = np.random.default_rng(332)
    for scale in (1.0, 1e-4):
        x = rng.normal(size=(80, 4))
        x[:, 0] *= scale
        y = x @ np.ones(4) + rng.normal(size=80)
        sizes = np.array([6, 18, 24, 32])
        groups = np.repeat(np.arange(len(sizes)), sizes)
        losses = []
        for i in range(len(sizes)):
            p = groups != i
            w = np.linalg.lstsq(x[p], y[p], rcond=1e-9)[0]
            losses.append(np.mean((x[~p] @ w - y[~p]) ** 2))
        assert b.errors(x, y, sizes) == pytest.approx(losses, abs=1e-9)
    with pytest.raises(ValueError):
        b.errors(x, y, sizes + 1)


def test_shared_support_must_be_estimable_on_every_complement():
    x = np.array([[1.0], [1.0], [0.0], [0.0]])
    assert b.errors(x, x[:, 0], np.array([2, 2])) is None


def test_ranking_and_shared_column_cache(monkeypatch):
    def stub(rows, info, rule, eq):
        return {"a": 0.2, "b": 0.1, "c": None}[eq["output"]]

    monkeypatch.setattr(b, "equation", stub)
    a = [
        {"equations": [{"output": name, "terms": []}], "rule": "left", "cost": cost}
        for name, cost in (("c", 2), ("a", 1), ("b", 2), ("b", 1))
    ]
    r = b.order(a, [], {})
    assert r["order"] == [3, 2, 1, 0]
    assert r["unique_equations"] == 3
    assert r["incomplete"] == 1
