"""Anonymous ports can overlap, change names or be unobserved."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.automatic_graphs import ports


def sample():
    rows = [
        {
            "trajectory_id": f"e{i}",
            "time": [0.0, 0.25, 1.0],
            "covariates": {},
            "inputs": {"b": [0.0, 1.0, 2.0], "a": [0.0, 3.0, float(i)]},
            "auxiliaries": {"flow": [1.0, -1.0, 0.0]},
            "targets": {"m": [0.0, 4.0, 2.0 + i]},
        }
        for i in range(3)
    ]
    c = {
        "family": "balance",
        "target": "m",
        "drivers": ["a", "b"],
        "auxiliaries": ["flow"],
    }
    return c, rows


def test_driver_assignment_and_measured_roles():
    c, r = sample()
    design = ports.design(c, r)
    graphs = ports.graphs(design)
    assert len(set(graphs)) == len(graphs)
    for g in graphs:
        assert set(g.supply + g.production + g.exchange) == {0, 1}
        assert g.supply and ports.Graph.restore(g.record()) == g
    assert {g.x for g in graphs} == {None, 2}
    assert {g.q for g in graphs} == {None, 2}
    assert any(g.production == g.supply == g.exchange == (0, 1) for g in graphs)
    e = inputs(r[0])
    h, signals, y0 = ports.arrays(design, e)
    assert h.tolist() == [0.25, 0.75]
    assert signals.shape == (3, 3) and np.isfinite(y0)
    with pytest.raises(ValueError):
        ports.arrays(design, r[0])
    rows = deepcopy(r)
    for row in rows:
        row["inputs"] = {"first": row["inputs"]["b"], "last": row["inputs"]["a"]}
    d2 = ports.design(c | {"drivers": ["first", "last"]}, rows)
    assert np.array_equal(signals, ports.arrays(d2, inputs(rows[0]))[1])
    for row in rows:
        row["inputs"]["first"] = row["inputs"]["last"]
    with pytest.raises(ValueError, match="Identical"):
        ports.design(c | {"drivers": ["first", "last"]}, rows)


def test_executable_equations_and_bounded_modulation():
    g = ports.Graph((0,), (1,), (0,), None, None, "depletion")
    p = dict.fromkeys(g.parameters(), 1.0)
    y = ports.initial(g, p, 0.0)
    assert ports.rhs(g, p, y, np.array([2.0, 3.0])) == pytest.approx([5.0, 2.0, 1.0])
    assert np.max(ports.gain(np.array([-1000.0, 1000.0]), 3.0)) <= np.exp(4)
    c, rows = sample()
    for r in rows:
        r["inputs"]["a"] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="Constant"):
        ports.design(c, rows)
