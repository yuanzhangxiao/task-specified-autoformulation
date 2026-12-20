"""Edges are derived from arguments, never names in a benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.graph_family import edits, partition, predict
from scripts.orion_cycles.search import initial


def test_support_union():
    fixed = set(partition.menu("fixed"))
    edges = set(partition.menu("edges"))
    assert (len(fixed), len(edges)) == (119, 25)
    assert fixed | edges == set(edits.MENU) and not fixed & edges
    assert partition.added("storage/Qv") == (("v", "m"),)
    assert partition.added("storage/xxv") == (("v", "m"), ("x", "m"))
    assert partition.added("speed/Qxv") == ()
    assert partition.added("storage/MMQ") == ()
    with pytest.raises(ValueError):
        partition.menu("unrestricted")


def test_only_new_steady_feedback_changes_storage_through_internal_state():
    p = [*initial(False, 1, None), 0.4]
    for tag in edits.MENU:
        z = [0.07, -0.6, -0.5, 0.12]
        changes = []
        for pos, name in [(1, "x"), (2, "v")]:
            direct = edits.field(z, -0.73, p, (tag,))[0]
            q = z.copy()
            q[pos] = 0.33
            if edits.field(q, -0.73, p, (tag,))[0] != direct:
                changes.append((name, "m"))
        assert tuple(sorted(changes)) == partition.added(tag)


def test_graph_restriction_resumes_without_crossing_domains(tmp_path, monkeypatch):
    pytest.importorskip("casadi")
    data = [
        partition.optimize.Event(
            np.linspace(0, 3, 40),
            np.sin(np.linspace(0, 3, 40)),
            np.cos(np.linspace(0, 3, 40)),
        )
    ]
    p = initial(False, 1, None)
    base = {
        "orientation": [1, 1],
        "input": "a",
        "target": "b",
        "scales": {
            "input": 1,
            "output": 1,
            "time": 1,
            "input_origin": 0,
            "output_origin": 0,
        },
    }
    path = tmp_path / "base"
    token = partition.sealed_write(path / "parent.json", {"parent": {"model": base}})[
        "artifact_sha256"
    ]
    monkeypatch.setattr(partition.optimize, "basis", lambda *_: (data, False, p))
    monkeypatch.setattr(partition.search, "ROUNDS", 1)

    def trial(panel, terms, init, pinned):
        return {
            "point": init.tolist(),
            "terms": list(terms),
            "calls": 1,
            "audit": {"training_nmse": 0.0},
        }

    monkeypatch.setattr(partition.optimize.Panel, "fit", trial)
    for arm in partition.ARMS:
        folder = tmp_path / arm
        args = (folder, "tag", arm, [], path, token)
        first = partition.run(*args)
        assert partition.run(*args) == first
        obj = partition.sealed_read(folder / "selected.json")
        assert bool(obj["added"]) == (arm == "edges")
        predict.unpack(obj["model"])
        with pytest.raises(ValueError, match="subset"):
            partition.run(*args[:-1], "other")
