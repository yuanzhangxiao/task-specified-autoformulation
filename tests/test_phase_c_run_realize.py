"""Independent fits can only replay on input-only requests with unchanged starts."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_gains import revision
from scripts.phase_c_run import realize
from tests.test_graph_family_predict import fixture
from tests.test_graph_gains_revision import arguments


def parent(layout, method):
    return {
        "method": method,
        "layout": layout,
        "domains": dict.fromkeys(layout["initial"], "unspecified"),
        "origin": {"public": "digest"},
        "measured_starts": layout["initial"],
        "artifact_sha256": "old",
    }


def test_expanded_equations_and_edges(monkeypatch):
    init, req = fixture()
    record = {"baseline": init, "feedback": None}
    info = realize._loop(record)
    assert set(info["dependencies"]) == {"@m", "@x", "@v", "measured"}
    assert "measured" not in info["dependencies"]["@v"]
    graph = record | {"feedback": {"state": "v", "gain": 0.4}}
    assert "measured" in realize._loop(graph)["dependencies"]["@v"]
    monkeypatch.setattr(realize.api, "graph", lambda _: None)
    layout = {k: sorted(v) for k, v in req.items() if k != "time"}
    pre = parent(layout, "cycle")
    out = realize._new(pre, realize.LOOP, graph, "receipt")
    assert realize.predict(out, [req])[0]["measured"][0] == req["initial"]["measured"]
    with pytest.raises(ValueError):
        realize.predict(out, [req | {"targets": {}}])
    broken = deepcopy(out)
    broken["model"]["feedback"]["gain"] += 1
    with pytest.raises(ValueError):
        realize.graph(broken)


def test_gain_equations_match_input_lag(tmp_path, monkeypatch):
    opt, choice, rows = arguments()
    fit = revision.refine(tmp_path, opt, choice, rows)
    monkeypatch.setattr(realize.api, "graph", lambda _: None)
    model = fit["model"]
    old = parent(model["graph"]["layout"], "compact") | {"model": model}
    out = realize.gain(old, fit)
    driver = out["model"]["trial"]["driver"]
    assert driver in realize.graph(out)["@input_lag"]
    req = inputs(rows[0])
    expected = revision.issue_one(fit, req)["attempts"][fit["choice"]]["predicted"]
    record = realize.predict(out, [req])[0]
    for y, vals in expected.items():
        np.testing.assert_allclose(record[y], vals)
    bad = fit | {"public": "changed"}
    bad.pop("artifact_sha256")
    with pytest.raises(ValueError):
        realize.gain(old, bad | {"artifact_sha256": content_hash(bad)})
