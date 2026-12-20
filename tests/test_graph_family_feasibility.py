"""Check that sign, scale, restart and budget survive the feasibility fit."""

import numpy as np
import pytest

from scripts.graph_family import feasibility as probe
from scripts.graph_family import feedback, return_study
from scripts.orion_cycles import search

pytest.importorskip("casadi")


def test_both_orientations_offset_and_cap():
    rows = [
        {
            "trajectory_id": k,
            "time": [0.0, 1.0, 2.0, 3.0, 4.0],
            "targets": {"y": vals},
            "inputs": {"u": [0.0, 0.0, 1.0, 2.0, 3.0]},
            "auxiliaries": {},
            "covariates": {},
        }
        for k, vals in (
            ("small", [0.0, 3.0, 2.0, 2.0, 2.0]),
            ("large", [1.0, 1.0, 2.0, 2.0, 2.0]),
        )
    ]
    proof = return_study.observe(rows)
    s = probe.data.prepare(rows)[2]
    start = search.initial(False, 1, 0.4)
    for sign in (-1, 1):
        graph = {"orientation": [1, sign], "input": "u", "target": "y", "scales": s}
        model = feedback.export(
            graph, {"point": [*start.tolist(), 0.2], "terms": []}, "x"
        )
        d, rows_idx = probe.aligned(rows[::-1], graph, proof)
        assert rows_idx.tolist() == [[4, 0]]
        val = np.concatenate([e.y[1:] for e in d])
        i, j = rows_idx[0]
        assert (val[i] - val[j]) * sign * s["output"] == pytest.approx(2.0)
        result = probe.resolve(rows, model, proof, cap=2)
        assert result["calls"] <= 2
        if result["qualified"]:
            assert result["verified_gap"] <= feedback.TOL
    with pytest.raises(ValueError):
        probe.aligned(rows, graph, {"reversals": []})
