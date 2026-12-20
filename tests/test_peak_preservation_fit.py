"""Guarded fitting consumes the original rows and enforces causal prediction."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.peak_preservation import fit, polish
from scripts.shape_response import cascade, revision
from tests.test_shape_response_landmarks import group

pytest.importorskip("casadi")


def test_skipped_fit_reused_only_with_original_data(tmp_path):
    rows = group()
    root = tmp_path / "out"
    assert fit.one(root, {}, rows[:1]) is None
    first = revision.fit(root / "first", None, rows)
    result = fit.fitting(root / "more", first, rows)
    fit.verify(result, first, rows)
    assert fit.attempts(result, {}) == {}
    assert result == fit.fitting(root / "more", first, rows)
    with pytest.raises(ValueError):
        fit.predict(result, [{}])
    with pytest.raises(ValueError):
        fit.check(result | {"choice": "sure"})
    with pytest.raises(ValueError):
        fit.fitting(root / "more", first, rows[:-1])
    with pytest.raises(ValueError):
        fit.verify(result, first, rows[:-1])


def test_training_rank_includes_distinct_structures_and_blocks_failed_fits():
    trial = {
        "metrics": {
            "misses": {"p": 1},
            "nmse": 0.2,
            "resolved": 5,
            "losses": [0.1, 0.3],
        },
        "kind": "coupled",
        "fit": {"graph": {"first": 0, "depth": 1, "slow": 1}},
        "review": {"reasons": ["previous_response"], "lost": [1]},
        "complexity": [6, 12],
    }
    trials = {str(i): deepcopy(trial) for i in range(1, 7)}
    for k, v in trials.items():
        v["metrics"]["nmse"] += int(k) * 0.001
    trials["5"]["fit"]["graph"]["depth"] = 2
    trials["4"]["review"] = {"reasons": [], "lost": []}
    trials["failed"] = {"failure": "numerical"}
    out = polish.ranks(trials)
    assert out[0] == "4" and len(out) == 4 and {"1", "5"} <= set(out)
    assert polish.ranks({}) == []


def test_tangents_orientation_and_resume_are_identical():
    from types import SimpleNamespace

    from tests.test_shape_response_cascade import fixture

    graph, d, p, t, _u, data = fixture("feedback")
    graph.update(first=1, units=[-2.0, 4.0])
    d["events"] = {str(k): {"onset": 0} for k in [0, 2, 3]}
    obs = [np.asarray([t * 0.0, np.sin(5 * t)]) for _ in data]
    for j, v in enumerate(obs):
        v[0] = j * np.sin(np.pi * t)
    rows = [
        m
        | {
            "trajectory_id": str(i),
            "targets": dict(zip(["b", "a"], v.tolist(), strict=True)),
        }
        for i, (m, v) in enumerate(zip(data, obs, strict=True))
    ]
    prob = SimpleNamespace(
        off=np.zeros((4, len(t), 2)),
        rhs=np.stack(obs).transpose(0, 2, 1) / [4.0, 2.0],
        std=np.array([4.0, 2.0]),
        t=t,
        d=d,
        w=np.array([0.5, 0.7]),
        names=["b", "a"],
        pools=SimpleNamespace(m=np.array([[1.0], [0.0], [1.0], [1.0]])),
    )
    stage = {
        "changes": [
            {
                "informative": True,
                "target": "b",
                "on": "2",
                "off": "0",
                "start": 1,
                "observed": float(
                    2 * np.sin(np.pi * t[np.argmax(abs(np.sin(np.pi * t)))])
                ),
                "shape": {"window": [1.0, 3.0]},
                "resolved": True,
                "adequate": True,
            }
        ]
    }
    trial = {
        "fit": {
            "graph": graph,
            "coefficients": dict(
                zip(
                    [k for k, _, _ in cascade.parameters(graph)],
                    p.tolist(),
                    strict=True,
                )
            ),
        }
    }

    def run():
        return polish.Objective(trial, prob, rows, stage)

    obj = run()
    w = np.random.default_rng(42).normal(size=len(p))
    a, b, c = obj.blocks(p)
    for q, lo, h in zip(
        (a, b, c), obj.blocks(p - w * 1e-6), obj.blocks(p + w * 1e-6), strict=True
    ):
        np.testing.assert_allclose(
            q[:, 1:] @ w, (h[:, 0] - lo[:, 0]) * 5.0e5, atol=3.0e-7, rtol=1.0e-4
        )
    assert obj.step_fit(p, weight=1.0, landmark=0.5, budget=2) == run().step_fit(
        p, weight=1.0, landmark=0.5, budget=2
    )
