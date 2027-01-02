"""Challenge a completed graph on exactly the samples a fitted parent must miss."""

from dataclasses import replace

import pytest

from scripts.graph_completion import numeric, relays, review, trace
from scripts.information_revision import resolution
from scripts.information_revision.intervals import Intervals
from scripts.robust_transfer import backup, menu
from tests.test_graph_completion_numeric import artificial


def test_frozen_removal_not_a_domain_failure_or_fresh_search(monkeypatch):
    p, g, parent = artificial()
    ev = Intervals(p.data)
    d = trace.diagnose(ev, parent["model"])
    item = relays.menu(p, ev, d, g, "square")[0][0]
    result = numeric.solve(ev, item)["audits"][0]
    v = review.point(p, item, result, "test")
    prior = review.signal(ev, d, parent)
    assert prior["focus_mse"] == pytest.approx(prior["null_mse"])
    e = review.audit(p, ev, d, parent, prior, v, item)
    assert not e["reasons"]
    assert e["response"]["focus_mse"] < prior["focus_mse"]
    assert e["removal"]["status"] == "contributes"
    original = {
        "mode": "combined",
        "selected": parent,
        "primary": backup.name(parent),
        "supported": menu.supported(p, parent),
        "alternatives": [],
    }
    assert review.package(p, original, None) is original
    with pytest.raises(ValueError, match="unapproved"):
        review.package(p, original, v)
    route = review.package(p, original, v | {"admissible": True})
    assert route["primary"] != original["primary"] and route["supported"]
    monkeypatch.setattr(
        resolution, "simulate", lambda *args: {"issues": ["domain violation"]}
    )
    assert review.remove(p.data, d, v, item)["status"] == "inconclusive"
    with pytest.raises(ValueError, match="challenger"):
        review.audit(p, ev, d, parent, prior, v, replace(item, kind="anchor"))


def test_no_trade_of_direction_for_aggregate_gain():
    w = {
        "gaps": [{"visible": True}],
        "focus_mse": 0.2,
        "null_mse": 0.2,
        "whole": {
            "mean_sq_error": 0.3,
            "pairs": [{"same_direction": True, "energy_recovered": 0.6}],
        },
    }
    x = {
        "gaps": [{"visible": False}],
        "focus_mse": 0.16,
        "null_mse": 0.2,
        "whole": {"mean_sq_error": 0.22, "pairs": [{"same_direction": False}]},
    }
    assert review.changes(w, x) == [
        "silent_on_obstructed_samples",
        "lost_successful_direction",
    ]
