"""Recheck causal memory in the fitted graph, including its initial conditions."""

import pytest

from scripts.graph_release.topology import Fact
from scripts.phase_c_run import evidence
from tests.test_graph_release_contrasts import _events

PROMPT = (
    "Predict y. Use observed initial values. u must influence y through a hidden state."
)


def record(proof, connected):
    return {
        "method": "example",
        "origin": {"public": proof["public"]},
        "artifact_sha256": "q",
        "layout": {"initial": ["y"]},
        "initials": {"y": "measured_start", "@z": 0.0},
        "equations": {},
        "dependencies": {"y": ["@z", "y"], "@z": ["u"] if connected else []},
        "measured_starts": ["y"],
        "graph_scope": "structural",
    }


def test_conditional_order_and_controlled_error_bounds():
    rows = _events()
    p = evidence.constraints(PROMPT, rows)
    assert p["probability"] == "no_declared_likelihood"
    rec = record(p, False)
    report = evidence.audit(p, rec)
    assert report["paths"] == "missing_required_route"
    assert report["obstructions"][0]["minimum_worst_error"] == 2.5
    p2 = evidence.constraints(PROMPT + " Error bound for y = 2.5.", rows)
    assert not p2["witnesses"]
    with pytest.raises(ValueError):
        evidence.audit(p2, rec)
    ok = evidence.audit(p, record(p, True))
    assert not ok["obstructions"] and not ok["missing"]
    assert ok["scientific_conclusion"] == "unresolved"
    assert (
        evidence.audit(p, rec | {"graph_scope": "limited"})["paths"] == "unknown_graph"
    )
    p3 = evidence.constraints(PROMPT + " Gaussian SD for y = .2.", rows)
    assert p3["probability"] == "requires_independent_assessment"


def test_support_with_initials_distinguishes_indirect_from_ongoing():
    proof = evidence.constraints(PROMPT, _events())
    model = record(proof, False)
    model["initials"]["@z"] = {
        "mode": "map",
        "state_initials": ["q"],
        "public_initials": [],
    }
    model["initials"]["@q"] = {"mode": "observed_initial", "channel": "u"}
    model["equations"] = {"symbols": {"q": "@q"}}
    model["dependencies"]["@q"] = []
    facts = evidence.support(model)
    assert Fact("u", "y", "initial") in facts
    assert Fact("u", "y", "path") not in facts
    model["initials"]["@q"] = {"mode": "value", "scope": "trajectory"}
    assert evidence.support(model) is None


def test_sign_from_forcing_and_ambiguous_auxiliary():
    r = _events()
    r[1]["targets"]["y"][-1] = -9.0
    p = evidence.constraints(PROMPT, r)
    (hit,) = evidence.isolated(p, record(p, True), r, [a["targets"] for a in r])
    assert hit["observed"] == hit["predicted"] == -9.0
    for a in r:
        a["auxiliaries"] = {"v": a["inputs"]["u"]}
    p = evidence.constraints(PROMPT, r)
    assert evidence.isolated(p, record(p, True), r, [a["targets"] for a in r]) == []
