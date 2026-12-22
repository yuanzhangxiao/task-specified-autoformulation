"""Regression controls discovered in an independent review using synthetic series."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.closed_response import structure
from scripts.coupled_revision.system import System
from scripts.graph_gains.flow import InputGraph
from scripts.phase_c_run import realize
from scripts.protected_rehearsal import shapes, wiring
from tests.test_closed_response_structure import TASK, solution


def neutral():
    rows, m = solution()
    g, c = m["graph"], structure.contracts(TASK, rows)
    f = InputGraph(m, "w", False)
    p = f.position.tolist()
    trial = {
        "driver": "w",
        "lag": False,
        "point": p,
        "model": f.description(p),
        "evidence": {"graph": f.check(c, p)},
    }
    payload = {"model": m, "trial": trial, "contract": c}
    record = realize._gain(payload) | {
        "layout": g["layout"],
        "method": realize.GAIN,
        "model": payload,
    }
    events = list(map(inputs, rows))
    for e in events:
        e["inputs"] = {"f": [0.0] * len(e["time"]), "w": [10.0] * len(e["time"])}
    return System.load(record, events), events


@pytest.mark.parametrize(
    "kind,driver,values", [("direct", "f", [0.25]), ("lag", "w", [0.25, 1.0])]
)
def test_neutral_origin_preserved_in_augmented_dynamics(kind, driver, values):
    team, events = neutral()
    center = wiring.origin(team, driver)
    link = {"kind": kind, "port": 1, "scale": 3.0, "origin": center, "driver": driver}
    model = wiring.convert(team.law, team.initial(), kind, values)
    ext = wiring.extend(team, events, link, values)
    outcome = ext.structural(model)
    assert outcome["eligible"] and outcome["augmented"]["rest_error"] < 1e-12
    assert outcome["augmented"]["abscissa"] < 0
    for q in ext.law.schedules:
        assert np.all(q.signals[:, -1] == 0.0)
    req = deepcopy(events[0])
    req["inputs"][driver][0] += 3.0
    assert wiring.signal(team, link, req)[0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="origin"):
        wiring.extend(team, events, link | {"origin": 7.0}, values)
    with pytest.raises(ValueError, match="Unspecified"):
        wiring.origin(team, "undeclared")


def test_depth_may_fail_on_the_forecast_clock_alone():
    t = np.arange(61)
    m = np.interp(t, [0, 10, 20, 40, 60], [0, 4, 3, 6, 1])
    y = m.copy()
    y[21] = 1.4

    def wrap(test):
        return {"shapes": [{"row": 0, "output": 0, "tests": test}]}

    a = shapes.trace(t, m, m, 1.0)
    b = shapes.trace(t, m, y, 1.0)
    assert b["high_turn2"]["ok"] and b["high_swing_first"]["ok"]
    assert not b["high_own_first"]["ok"] and b["high_own_first"][
        "predicted"
    ] == pytest.approx(2.6)
    assert "feature/0/0/high_own_first" in shapes.lost(wrap(a), wrap(b))


def test_equal_strength_uses_coordinates():
    data = {
        "inputs": {"x": {"support": "single_event", "comparison_target": "a"}},
        "failures": [],
        "unresolved": [],
        "pairs": [
            {
                "driver": "x",
                "rms": 1.0,
                "target": "a",
                "mandatory": True,
                "error_sd": 0,
                "informative": True,
                "adequate": True,
            },
            {
                "driver": "x",
                "rms": 2.0,
                "target": "b",
                "mandatory": False,
                "error_sd": 1,
                "informative": True,
                "adequate": False,
            },
        ],
    }
    scales = {"b": 2.0, "a": 1.0}
    shapes.order_targets(data, ["b", "a"], scales)
    assert (
        data["failures"] == ["x"] and data["strongest_rare_mismatch"]["target"] == "b"
    )
    assert data["inputs"]["x"]["comparison_target"] == "b"
    assert [q["mandatory"] for q in data["pairs"]] == [False, True]
    with pytest.raises(ValueError):
        shapes.order_targets(data, ["b", "a"], scales | {"b": 4.0})
