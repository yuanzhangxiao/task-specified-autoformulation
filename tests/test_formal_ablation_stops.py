"""Counterfactual stops must precede every downstream decision they exclude."""

import pytest

from scripts.formal_ablations import archives, stops


def _sample():
    prefix = {
        "status": "assessed",
        "grid": {"fine": 8},
        "stages": {
            k: {
                "id": k,
                "review": {"report": {"nmse": x}},
                "model": {"terms": [], "point": [x]},
            }
            for k, x in [("parent", 2), ("refit", 1)]
        },
        "slots": [{"tag": k, "calls": 2, "audits": []} for k in ("refit0", "expand0")],
    }
    result = {
        "rule": {"route": {"kind": "direct"}},
        "graph": "new",
        "report": {},
        "start_report": {},
        "start_rule": {"route": None},
        "recovery": {"outcome": "graph_repaired"},
        "slots": [{"tag": k, "calls": 2, "audits": []} for k in ("focused0", "route0")],
    }
    return {
        "result": result,
        "prefix": prefix,
        "original_graph": "base",
        "artifact_sha256": "source",
    }


def test_stop_before_graph_retains_only_refits_and_no_future_graph():
    source = _sample()
    for count, key in enumerate(
        ["parent", "coefficients", "equations", "no_route", "frozen"]
    ):
        rule, graph, _, slots, _, _ = stops.stop(key, source)
        assert len(slots) == count
        assert bool(rule.get("route")) == (key == "frozen")
        assert graph == ("new" if key == "frozen" else "base")
    source["result"]["slots"].reverse()
    with pytest.raises(ValueError, match="stage order"):
        stops.stop("no_route", source)


def test_stop_keeps_successful_focused_repair():
    doc = _sample()
    q = doc["result"]
    q["slots"].pop()
    q["rule"] = {"id": "focus-repaired", "route": None}
    assert stops.stop("no_route", doc)[0] == q["rule"]
    assert not stops.stop("no_route", doc)[4]
    with pytest.raises(ValueError, match="Unknown"):
        stops.stop("best-validation", doc)


def test_model_comparison_ignores_solver_and_source_labels():
    rule = {
        "choice": "original",
        "target": None,
        "route": None,
        "parts": 8,
        "model": {"point": [0.2], "terms": [{"source": "20b", "operation": "T"}]},
    }
    before = archives.mathematical(rule)
    rule["choice"] = "slot-1"
    rule["model"]["terms"][0]["source"] = "bank"
    assert archives.mathematical(rule) == before
    rule["model"]["point"] = [0.25]
    assert archives.mathematical(rule) != before
