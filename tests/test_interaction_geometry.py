"""Test compact summaries without any registered task or simulator."""

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.curve_families import grammar, search
from scripts.interaction_evidence import evidence, geometry


def sample():
    coords = np.random.default_rng(551).uniform(-1, 1, (256, 2))
    terms = evidence.powers(2)
    columns = np.column_stack([coords[:, ids].prod(1) for ids in terms])
    return evidence.Panel(
        ("a", "b"),
        coords,
        (64,) * 4,
        1,
        (coords[:, 0] - coords[:, 1]) ** 3,
        np.empty((len(coords), 0)),
        columns,
    )


def test_angle_and_joint_reversal_follow_held_event_residual():
    p = sample()
    hint = geometry.describe(p)
    assert hint["direction"] == [1, -1]
    assert hint["one_direction"] > 0.99
    assert hint["separate_curves"] < 0.75
    assert hint["reversal"]["both"]["odd"] > 0.99
    assert hint["reversal"]["both"]["even"] < 0.2
    assert "sin((X-Y))" in geometry.fixed(hint)
    x, y = p.levels.T
    other = geometry.describe(replace(p, residual=x**2 * y))
    assert other["reversal"]["X"]["even"] > 0.99
    assert other["reversal"]["Y"]["odd"] > 0.99
    for a in range(36):
        axis = np.array([np.cos(np.pi * a / 36), np.sin(np.pi * a / 36)])
        forms = geometry.fixed(dict(hint, direction=axis))
        assert len(forms) == 3
        for f in forms:
            grammar.compile_shape(f)


def test_projection_rotation_reproduces_all_five_powers():
    panel = sample()
    y = panel.levels @ np.array([0.7, -0.3])
    d = np.array([[t.count(0), t.count(1)] for t in evidence.powers(2)])
    np.testing.assert_allclose(
        geometry.direction(panel.columns, d, (0.7, -0.3)),
        y[:, None] ** np.arange(1, 6),
        atol=1e-14,
    )


def test_decline_uninformative_or_collinear_inputs():
    p = sample()
    for item in (
        replace(p, residual=p.residual * 0),
        replace(p, sizes=(256,)),
        replace(p, levels=np.tile(p.levels[:, 0, None], (1, 2))),
    ):
        clue = geometry.describe(item)
        assert "direction" not in clue
        assert geometry.fixed(clue) == list(search.CURVES)


def test_matched_instruction_differs_only_by_measurements():
    base = {
        "schema": grammar.SCHEMA,
        "messages": [
            {"role": "system", "content": "test"},
            {"role": "user", "content": json.dumps({"available_sources": ["a", "b"]})},
        ],
    }
    clue = geometry.describe(sample())
    a, b = [geometry.packet(base, clue, k) for k in geometry.ARMS]
    assert a["messages"][0] == b["messages"][0]
    data = json.loads(b["messages"][1]["content"])
    assert data.pop("dependency_clues") == clue
    assert data == json.loads(a["messages"][1]["content"])
    with pytest.raises(ValueError):
        geometry.packet(base, dict(clue, pair=["x", "b"]), "guided")
