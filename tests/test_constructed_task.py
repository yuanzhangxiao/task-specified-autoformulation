"""Public held levels must not become a ramp ending in an unseen stimulus."""

import copy

import numpy as np
import pytest

from scripts.constructed_assessment.task import (
    features,
    library,
    nominate,
    prepare,
    settings,
)
from scripts.graph_release.basis import Term


def packet(query=1, *, seed=187, memory=False):
    rng = np.random.default_rng(seed)
    x = rng.integers(-1, 2, size=(8, 3, 17)).astype(float)
    x[:, :, 0] = 0
    y = x[:, query].copy()
    if memory:
        for i in range(16):
            y[:, i + 1] = y[:, i] + (1 - np.exp(-4 / 16)) * (x[:, query, i] - y[:, i])
    y = 1.25 + 1.5 * y + 0.5 * x[:, (query + 1) % 3]
    b = rng.integers(-1, 2, size=(4, 3, 17)).astype(float)
    b[:, :, 0] = 0
    b = np.repeat(b, 2, axis=0)
    b[::2, query, 1:8] = 1 - b[::2, query, 1:8] / 2
    b[1::2, query, 1:8] = 0
    return {
        "time": np.linspace(0, 1, 17).tolist(),
        "sd": 0.1,
        "query": query,
        "a": {"x": x.tolist(), "y": y.tolist()},
        "b": {"x": b.tolist()},
    }


def test_timing_and_exact_held_evolution():
    doc = packet()
    doc["time"] = np.linspace(7, 12, 17).tolist()
    task = prepare(doc, settings())
    raw = task.d.b[:, task.d.query]
    terms = tuple(Term("linear", (task.source,), r) for r in (-1, 0, 4))
    direct, integrated, lag = (
        features(task, terms, train=False).reshape(8, 16, 3).transpose(2, 0, 1)
    )
    assert np.array_equal(direct, raw[:, 1:])
    assert integrated == pytest.approx(np.cumsum(raw[:, :-1] / 16, axis=1))
    assert not lag[:, 0].any()
    assert lag[:, 1] == pytest.approx(raw[:, 1] * (1 - np.exp(-4 / 16)))
    assert lag[:, 1:] == pytest.approx(
        lag[:, :-1] * np.exp(-0.25) + raw[:, 1:-1] * (1 - np.exp(-0.25))
    )
    assert task.outcome({"y": doc["a"]["y"]}) == pytest.approx(task.a)


def test_no_assessment_response_or_queried_ban_in_search():
    cfg = settings()
    doc = packet()
    for extra in (
        {"b": doc["b"] | {"y": None}},
        {"truth": 2},
        {"sd": True},
        {"query": True},
    ):
        with pytest.raises(ValueError):
            prepare(doc | extra, cfg)
    with pytest.raises(ValueError, match="queried"):
        prepare(doc, cfg, background="x1 cannot influence y.")
    task = prepare(doc, cfg, background="x2 must influence y.")
    assert task.rule["required"][0][0].source == "x2"
    other = copy.deepcopy(doc["a"]["y"])
    for event in other:
        event[0] += 1
    with pytest.raises(ValueError, match="start"):
        task.outcome({"y": other})


def test_nomination_cannot_see_assessment_schedule_or_query():
    doc = packet()
    cfg = settings()

    def nominal(row):
        task = prepare(row, cfg)
        terms = library(task, True)
        x = features(task, terms, train=True)
        return nominate(task, terms, x, cfg["width"])

    baseline = nominal(doc)
    assert nominal(doc | {"query": 0}) == baseline
    doc["b"]["x"][0][0][-1] += 500
    assert nominal(doc) == baseline
