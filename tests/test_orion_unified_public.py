"""Original controlled-language engines retain their reviewed singleton forecast."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.forecast_all import reference
from scripts.graph_release import frozen
from scripts.orion_unified import api
from tests.test_graph_release_bounded import fixture as bounded_case
from tests.test_graph_release_construct import PROMPT, records
from tests.test_graph_release_flow_search import simulated
from tests.test_orion_unified import _seal


def _cases(engine):
    if engine == "portable":
        return (
            PROMPT + " u must affect y through a hidden state. v cannot affect y."
            " y must stay positive. Error bound for y=1e-7.",
            records(pattern="memory"),
        )
    if engine == "continuous":
        return (
            PROMPT
            + " u must influence y. v must influence y. Error bound for y=.0001.",
            simulated(),
        )
    return bounded_case()


def _bundle(parent, prompt, rows):
    """Only the surrounding panel is synthetic. The frozen fit and guard are real."""
    public = parent["public"]
    fit = _seal(
        public=public,
        original_route=parent["route"],
        original_action=parent["action"],
        scientific_report="report",
        order=["original", "persistence"],
        channel_scope=reference.roles(prompt, rows),
        layout={k: sorted(v) for k, v in inputs(rows[0]).items() if k != "time"},
    )
    panel = _seal(
        public=public,
        previous=fit["artifact_sha256"],
        scientific_report=fit["scientific_report"],
        order=fit["order"],
    )
    proposal = _seal(public=public)
    choice = _seal(
        public=public,
        name=None,
        compact=proposal["artifact_sha256"],
        parent=panel["artifact_sha256"],
    )
    return {"decision": panel, "ctx": {"fit": fit, "parent": parent}}, proposal, choice


@pytest.mark.parametrize("engine", ["portable", "continuous", "bounded"])
def test_reviewed_original_engines_round_trip(tmp_path, engine):
    prompt, rows = _cases(engine)
    parent = frozen.fit(tmp_path, prompt, rows)
    assert parent["engine"] == engine and parent["review"]["verdict"] == "pass"
    out = api.export(_bundle(parent, prompt, rows), "original")
    record = json.loads(json.dumps(out, allow_nan=False))
    assert record["origin"]["original_route"] == parent["route"]
    assert record["origin"]["original_action"] == parent["action"]
    assert record["measured_starts"] == ["y"]
    assert record["graph_scope"] == "conservative"
    assert record["equations"] and record["parameters"]
    edges = api.graph(record)
    event = inputs(rows[1])
    if engine == "portable":
        assert "u" not in edges["y"]
        assert any(z.startswith("@") and "u" in edges[z] for z in edges["y"])
        assert not any("v" in links for links in edges.values())
        assert record["domains"] == {"y": "positive"}
        with pytest.raises(ValueError):
            api.predict(record, [event | {"initial": {"y": 0.0}}])
    elif engine == "continuous":
        assert {"u", "v", "y"} <= set(edges["y"])
    else:
        assert {"u", "@start:u"} <= set(edges["y"])
        assert edges["@start:u"] == []
        assert record["origin"]["original_route"] == "warning"
    assert api.predict(record, [event]) == frozen.predict(parent, [event])
    with pytest.raises(ValueError):
        api.predict(record, [rows[1]])

    # A changed nested model must fail even when re-packaged in a fresh panel.
    broken = deepcopy(parent)
    payload = broken["payload"]
    payload.get("choice", payload)["model"]["equations"] = []
    broken.pop("artifact_sha256")
    with pytest.raises(ValueError):
        api.export(_bundle(_seal(**broken), prompt, rows), "original")


def test_fixed_modes_share_rates_and_separate_starts():
    from scripts.orion_unified import controlled

    m = {
        "contract": {"targets": ["result"], "covariates": ["scalar"]},
        "settings": {"duration": 2.0, "scale": {"p": 1.0, "q": 3.0, "scalar": 2.0}},
        "equations": [
            {
                "output": "result",
                "terms": [
                    ["start", ["p"], 1],
                    ["difference", ["q"], 1],
                    ["linear", ["p"], 0],
                    ["square", ["q"], 4],
                    ["linear", ["scalar"], -1],
                ],
                "gains": [0.5, 1.0, 2.0, 0.0, 4.0],
            }
        ],
    }
    _, _, _, edges = controlled._fixed(m)
    assert edges == {
        "result": ["@af_mode_0_result", "@af_mode_1_result"],
        "@af_mode_1_result": ["@af_mode_1_result", "@start:p", "@start:q", "q"],
        "@af_mode_0_result": ["p"],
        "@start:p": [],
        "@start:q": [],
    }


def test_continuous_nonlinear_feedback_prior_and_posterior_lag():
    from scripts.orion_unified import controlled

    m = {
        "contract": {"targets": ["reading"]},
        "settings": {"min_rate": 0.05, "max_rate": 10.0, "external": ["excitation"]},
        "rule": "linear",
        "equations": [
            {
                "output": "reading",
                "terms": [
                    {
                        "atom": ["hill", ["excitation"], "after", True],
                        "seed": [2.0, 1.0],
                        "gain": 3.0,
                    },
                    {
                        "atom": ["linear", ["reading"], "serial", False],
                        "seed": [1.0],
                        "gain": -1.0,
                    },
                    {
                        "atom": ["square", ["excitation"], "identity", False],
                        "seed": [],
                        "gain": 0.0,
                    },
                ],
            }
        ],
    }
    _, _, starts, edges = controlled._flow(m)
    assert edges == {
        "reading": ["@af_reading_0_0", "@af_reading_1_1", "reading"],
        "@af_reading_0_0": ["@af_reading_0_0", "excitation"],
        "@af_reading_1_0": ["@af_reading_1_0", "reading"],
        "@af_reading_1_1": ["@af_reading_1_0", "@af_reading_1_1"],
    }
    assert all(starts[k] == 0 for k in edges if k != "reading")
