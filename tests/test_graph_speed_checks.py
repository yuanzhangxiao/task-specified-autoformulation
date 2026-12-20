"""Protect a response on every fitting event. Do not trade away one peak."""

from copy import deepcopy

import pytest

from scripts.graph_speed import diagnostics
from tests.test_graph_speed_fit import sample


def report():
    return {
        "domains": [],
        "nmse": 0.8,
        "misses": {"a": 1, "b": 0},
        "changes": [
            {
                "driver": "u",
                "on": "e",
                "off": "f",
                "target": "a",
                "resolved": True,
                "adequate": True,
            }
        ],
        "per_target": {"a": 1.0, "b": 0.6},
        "pulses": {
            "features": {
                "e": {"a": {"informative": True, "error": False}},
                "f": {"a": {"informative": True, "error": True}},
            }
        },
    }


def test_protect_every_success():
    old = report()
    now = {**deepcopy(old), "nmse": 0.7}
    assert diagnostics.compare(old, now, True)["accepted"]
    assert not diagnostics.compare(old, now, False)["accepted"]
    now["changes"][0]["adequate"] = False
    assert not diagnostics.compare(old, now, True)["accepted"]
    now["pulses"]["features"]["e"]["a"]["error"] = True
    now["pulses"]["features"]["f"]["a"]["error"] = False
    now["per_target"]["b"] = 0.61
    diff = diagnostics.compare(old, now, True)
    assert diff["lost_peaks"] == [["e", "a"]]
    assert "target_loss" in diff["reasons"]
    assert "lost_peak" in diff["reasons"]


@pytest.mark.parametrize("kind", ["cycle", "oscillator"])
def test_feedback_paths_with_amendment(kind):
    g, rows, sd, s = sample(kind)
    point = g.init(1)
    point[-1] = 0.4
    history, report = diagnostics.measure(g, rows, sd, {}, None, point, s)
    assert len(report["checks"]["effects"]) == 6 and report["mesh"][-1]["sd"] < 1e-4
    assert history["nmse"] > 0 and history["domains"] == []
    point[0] = 0.0
    with pytest.raises(ValueError, match="Invalid fitted"):
        diagnostics.measure(g, rows, sd, {}, None, point, s)
