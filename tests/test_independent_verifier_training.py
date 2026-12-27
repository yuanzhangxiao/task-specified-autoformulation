"""Exercise sparse and dense fitting with a generated, unnamed oscillator."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import fit, graph
from scripts.independent_verifier import probes, training
from scripts.joint_construction import replay
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_rivals_grammar import problem


def thin(rows):
    return [
        r
        | {
            "observed": [i % 2 == 0 for i in range(len(r["time"]))],
            "targets": {k: y[::2] for k, y in r["targets"].items()},
        }
        for r in rows
    ]


def test_sparse_fit_uses_only_readings_and_preserves_clock():
    rows, model = oscillator()
    t = training.Training.prepare(brief(), thin(rows))
    assert len(t.measured) == 600 and t.measured.sum() == 300
    x = t.data.reference.copy()
    x[:, ~t.measured] += 100
    assert t.loss(x)["loss"] == 0
    x[:, t.measured] += 1.0 / t.data.mesh.weight[0]
    assert t.loss(x)["loss"] == pytest.approx(1)
    r = training.sparse_fit(t, model, 0)
    assert not r["issues"] and r["loss"] < 1.0e-6
    assert r["work"]["local"] + r["work"]["rollout"] <= fit.LIMIT
    assert r == training.sparse_fit(t, model, 0)


def test_dense_matches_old_kernel_and_renaming():
    rows, model = oscillator()
    t = training.Training.prepare(brief(), rows)
    b, changed = replay.rename(t.brief, rows)
    assert probes.roster(t) == probes.roster(training.Training.prepare(b, changed))
    assert training.sparse_fit(t, model, 0) == fit.train(t.brief, t.data, model, 0)
    assert len(probes.roster(t)) == 20


def test_incomplete_mask_and_stale_structure_are_rejected():
    rows, _ = oscillator()
    bad = thin(rows)
    bad[0]["observed"][0] = False
    with pytest.raises(ValueError, match="mask"):
        training.Training.prepare(brief(), bad)
    bad = thin(rows)
    bad[1]["targets"]["position"].pop()
    with pytest.raises(ValueError, match="mask"):
        training.Training.prepare(brief(), bad)
    t = training.Training.prepare(brief(), rows)
    with pytest.raises(ValueError, match="graph"):
        probes.trial(t, probes.roster(t)["r00"] | {"structure": "stale"})
    with pytest.raises(ValueError):
        t.loss(np.empty((1, 0)))


def test_unreferenced_measurements_are_integrated_too():
    task = problem(
        ["flow"],
        ["reservoir", "sensor"],
        [{"source": "flow", "target": "reservoir", "kind": "delayed_path"}],
    )
    b = training.Brief("", task)
    focus = probes.Endpoints("", task)
    assert focus.y == ("y1",)
    base = graph.Model(
        ("signed",),
        (
            graph.Flow(("+z1",), "level", ("u1",)),
            graph.Flow(("+y1",), "level", ("z1",)),
        ),
    )
    extra = [{"y": "y2", "u": "u1"}]
    out = probes.attach(base, b, extra)
    assert out.edges == base.edges | {("y2", "y2"), ("u1", "y2")}
    with pytest.raises(ValueError):
        probes.attach(replace(base, flows=base.flows * 10), b, extra)
