"""A dynamic path, its sign and the absence of shortcuts are different claims."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import audit, fit, graph, integrate
from scripts.hypothesis_selection import episodes, evidence
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


def profile(edges, declared=None):
    return audit.Profile(("z1", "z2"), set(declared or edges), edges, None, [])


def check(p, kind, source="u1", **more):
    claim = {"source": source, "target": "y1", "kind": kind}
    return evidence.classify(claim, p, None, [], set(), **({"episodes": []} | more))


def test_cut_can_reject_bypasses_through_other_measured_states():
    relay = {("u1", "z1"): "+", ("z1", "y1"): "+"}
    bypass = {("u1", "y2"): "+", ("y2", "y1"): "-"}
    p = profile(relay | bypass)
    r = check(p, "exclusive_relay")
    assert r["veto"] and r["status"] == "conflict"
    assert r["active_paths"]["bypass"] == [("u1", "y2", "y1")]
    assert check(p, "hidden_relay")["status"] == "consistent"
    assert check(p, "positive_relay")["status"] == "consistent"
    assert check(p, "negative_relay")["status"] == "conflict"
    dormant = check(profile(relay, relay | bypass), "exclusive_relay")
    assert not dormant["veto"] and dormant["status"] == "unresolved"
    assert check(profile(relay), "exclusive_relay")["status"] == "consistent"


def test_signed_hidden_return_is_not_an_upstream_relay():
    edges = {("u1", "y1"): "+", ("y1", "z2"): "+", ("z2", "y1"): "-"}
    p = profile(edges)
    assert check(p, "negative_loop", "y1")["status"] == "consistent"
    assert check(p, "positive_loop", "y1")["status"] == "conflict"
    assert check(p, "positive_relay")["status"] == "conflict"
    assert check(p, "exclusive_relay")["veto"]
    x = profile(edges | {("y1", "z2"): "-", ("z2", "y1"): "+"})
    assert check(x, "negative_loop", "y1")["status"] == "consistent"
    x.active["y1", "z2"] = "mixed"
    assert check(x, "negative_loop", "y1")["status"] == "unresolved"
    assert check(x, "return_loop", "y1")["status"] == "consistent"
    with pytest.raises(ValueError, match="source"):
        check(p, "positive_loop")


def test_depleting_flow_and_exclusivity_can_be_separated():
    effects = {
        ("u1", "z2"): "+",
        ("z1", "z2"): "+",
        ("u1", "z1"): "-",
        ("z1", "z1"): "-",
        ("z2", "y1"): "+",
    }
    flow = graph.Flow(("-z1", "+z2"), "level", ("u1", "z1"))
    safe = {"z1", "z2", "u1"}

    def grade(e, f=flow, support=safe):
        model = graph.Model(("stock", "stock"), (f,))
        return evidence.limited_production(profile(e), model, [1], support, "u1", "y1")

    assert grade(effects)["status"] == "consistent"
    assert check(profile(effects), "exclusive_relay")["status"] == "consistent"
    assert grade(effects, support=safe - {"u1"})["status"] == "unresolved"
    assert not grade(effects, replace(flow, shape="inhibit"))["witnesses"]
    assert not grade(effects, replace(flow, effects=("+z2",)))["witnesses"]
    assert not grade(effects | {("z2", "y1"): "-"})["witnesses"]
    immediate = {("u1", "y1"): "+", ("z1", "y1"): "+", ("u1", "z1"): "-"}
    assert grade(immediate, replace(flow, effects=("-z1", "+y1")))["witnesses"]
    assert check(profile(immediate), "exclusive_relay")["veto"]


def test_compensation_needs_an_excursion_on_held_drives():
    sample = {
        "time": list(range(6)),
        "inputs": {"drive": [2, 2, 4, 4, 4, 4]},
        "auxiliaries": {"load": [1] * 6},
        "targets": {"position": [9, 9, 8, 7, 8, 9]},
    }

    def judge(z):
        info = episodes.inspect(brief(), [sample], [{"position": z}])
        assert info[0]["source"] == "u1"
        return check(profile({}), "adaptation", episodes=info)["status"]

    assert judge([4, 4, 3, 2, 2, 3]) == "consistent"
    for z in ([1] * 6, [1, 1, 2, 3, 2, 1], [6, 6, 5, 4, 3, 2]):
        assert judge(z) == "conflict"
    sample["targets"]["position"] = [9] * 6
    assert judge([4, 4, 3, 2, 2, 3]) == "unresolved"
    with pytest.raises(ValueError, match="curve"):
        episodes.inspect(brief(), [sample], [])


def test_replay_checks_the_sealed_fit_and_uses_fitting_only():
    rows, model = oscillator()
    data = integrate.Data.prepare(brief(), rows)
    result = fit.train(brief(), data, model, 0)
    assert not episodes.replay(brief(), data, rows, model, result)
    assert not evidence.nonnegative(brief(), model, rows)
    with pytest.raises(ValueError, match="coefficients"):
        episodes.replay(brief(), data, rows, model, result | {"loss": np.inf})
