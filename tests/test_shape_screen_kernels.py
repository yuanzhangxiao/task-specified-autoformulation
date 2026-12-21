"""Replay independently registered parents without post-start outcomes."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.automatic_graphs import ports, rollout
from scripts.graph_family import feedback
from scripts.graph_gains.flow import InputGraph
from scripts.phase_c_run import realize
from scripts.shape_screen import flow, kernels
from tests.test_automatic_graphs_ports import sample
from tests.test_graph_family_predict import fixture
from tests.test_graph_speed_solver import example

pytest.importorskip("casadi")


def _record(m, layout, dependencies, method):
    return {
        "model": m,
        "layout": layout,
        "dependencies": dependencies,
        "method": method,
        "equations": {},
    }


def _check(record, designs, expected, steps):
    law = kernels.load(record, designs)
    base, _, _ = flow.simulate(law, steps, theta=np.zeros(len(law.free)))
    for values, ref in zip(base, expected, strict=True):
        for j, name in enumerate(law.targets):
            np.testing.assert_allclose(values[:, j], ref[name], rtol=1e-6, atol=2e-7)
    with pytest.raises(ValueError):
        kernels.load(record, [designs[0] | {"targets": expected[0]}])
    return law


@pytest.mark.parametrize("edge", [None, {"state": "x", "gain": 0.53}])
def test_loop(edge):
    base, request = fixture()
    m = {"baseline": base, "feedback": edge}
    layout = {k: sorted(v) for k, v in request.items() if k != "time"}
    record = _record(m, layout, realize._loop(m)["dependencies"], realize.LOOP)
    ref = feedback.forecast(m, request)["predicted"]
    _check(record, [request], [{"measured": ref}], 32)


def test_balance():
    contract, rows = sample()
    d = ports.design(contract, rows)
    events = [inputs(z) for z in rows]
    g = ports.Graph((1,), (0,), (0,), None, None, "depletion", True)
    trial = {
        "graph": g.record(),
        "p": dict.fromkeys(g.parameters(), 0.32),
        "substeps": 3,
    }
    model = {"models": {"selected": 0}, "search": {"design": d, "roster": [trial]}}
    record = _record(
        model,
        d["layout"],
        {"@source": ["@source"], "@exchange": ["m"], "m": ["@source"]},
        "balance",
    )
    _check(record, events, rollout.precision(trial, d, events), 3)


@pytest.mark.parametrize("lag", [True, False])
def test_gain_and_linked_fluxes(lag):
    old, request = example("compact")
    graph = InputGraph(old.model, "w", lag)
    point = graph.position.copy()
    if lag:
        point[-2] = 0.3
    m = {
        "model": old.model,
        "trial": {"point": point.tolist(), "driver": "w", "lag": lag},
    }
    g = old.g
    keys = [*g["targets"], "@return", "@lag"]
    if lag:
        keys += ["@input_lag"]
    record = _record(m, g["layout"], {k: ["w"] for k in keys}, realize.GAIN)
    expected = graph.independent(request, point, [])
    law = _check(record, [request], [expected], 48)
    assert {s.name for s in law.ports} == set(keys)


def test_new_representation_fails_closed():
    with pytest.raises(ValueError, match="Unsupported"):
        kernels.load(_record({}, {}, {}, "new"), [])
