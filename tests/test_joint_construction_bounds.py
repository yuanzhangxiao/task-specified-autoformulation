"""Invented systems, exact reversals and conservative coefficient-free bounds."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.joint_construction import bounds
from tests.test_feedback_paths_campaign import brief


def rows():
    return [
        {
            "time": [0, 1, 2, 3],
            "inputs": {"drive": [1, 1, 1, 1]},
            "auxiliaries": {"load": [1] * 4},
            "covariates": {},
            "targets": {"position": x},
        }
        for x in [[1, 3, 1, 2], [2, 2, 3, 2]]
    ]


def test_order_requires_identical_forcing_and_common_preparation():
    b = brief()
    data = rows()
    obs = bounds.observe(b, data, clean=True)
    m = Model(
        ("signed",),
        (Flow(("+z1",), "level", ("u1",)), Flow(("+y1",), "level", ("z1",), True)),
    )
    assert bounds.screen(m, obs)["reversals"]
    assert not bounds.screen(m, bounds.observe(b, data, clean=False))["excluded"]
    feedback = replace(m, flows=(*m.flows, Flow(("-z1",), "level", ("y1",))))
    assert not bounds.screen(feedback, obs)["excluded"]
    b2 = replace(
        b,
        task=b.task.model_copy(
            update={"initialization": "shared_causal_initialization"}
        ),
    )
    assert not bounds.observe(b2, data, clean=True).reversals
    data[0]["inputs"]["drive"][1] += 1e-12
    assert not bounds.observe(b, data, clean=True).reversals


def test_no_sink_and_zero_start_are_different_claims():
    obs = bounds.observe(brief(), rows(), clean=True)
    m = Model(
        ("stock", "zero"),
        (
            Flow(("-z1", "+z2"), "level", ("u1", "z1")),
            Flow(("-z2",), "level", ("z2",)),
            Flow(("+y1",), "level", ("z2",)),
        ),
    )
    s = bounds.screen(m, obs)
    assert s["monotone"]["y1"]["direction"] == "+"
    assert s["lower_bound"] > 0 and s["excluded"]
    for extra in [
        Flow(("-z2",), "inhibit", ("z2",)),
        Flow(("-y1",), "level", ("y1",)),
        Flow(("+z2",), "sin", ("z1",)),
        Flow(("+z2",), "level", ("z1",), True),
    ]:
        assert not bounds.screen(replace(m, flows=(*m.flows, extra)), obs)["monotone"]
    assert not bounds.screen(m, replace(obs, nonnegative=frozenset()))["monotone"]
    assert not bounds.screen(m, replace(obs, clean=False))["excluded"]


def test_bound_pools_violations_and_enforces_initial_level():
    x = np.array([[0, 2, 0, 2], [2, 0, 1, 2]])
    assert bounds.monotone_floor(x, 1, 1) == pytest.approx(7 / 6)
    assert bounds.monotone_floor(-x, -1, 2) == pytest.approx(7 / 24)
    for params in [(x, 0, 1), (x, 1, 0), (x[:, 0], 1, 2), (x * np.nan, 1, 2)]:
        with pytest.raises(ValueError):
            bounds.monotone_floor(*params)
