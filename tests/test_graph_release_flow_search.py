"""Response equations and graph optimization use the same mechanism obligations."""

import numpy as np

from scripts.graph_release import basis, construct, language
from scripts.graph_release import flow_search as fs
from scripts.graph_release.flow_terms import Atom, geometry
from scripts.graph_release.topology import Fact
from tests.test_graph_release_construct import PROMPT, records


def simulated():
    r = records(n=4)
    for item in r:
        dt = np.diff(item["time"])
        u = np.array(item["inputs"]["u"])
        v = np.array(item["inputs"]["v"])
        out = [0.25]
        for h, p, w in zip(dt, u[:-1], v[:-1], strict=True):
            target = 0.2 + 0.3 * p - w
            out.append(float(target + (out[-1] - target) * np.exp(-5.7 * h)))
        item["targets"]["y"] = out
    return r


def test_left_interval_estimation_selects_sources_and_feedback():
    r = simulated()
    c = language.interpret(PROMPT + " u must affect y. v must affect y.", r)
    info = geometry(c, r, basis.settings(r, c))
    evidence = construct.compile_evidence(c, r)
    proposal = fs.proposals(r, c, info, evidence, "left")
    fitted = min(proposal["models"], key=lambda model: model["local"])
    assert fitted["cost"] == 4
    assert {Atom.parse(term["atom"]) for term in fitted["equations"][0]["terms"]} == {
        Atom("one"),
        Atom("linear", ("u",)),
        Atom("linear", ("v",)),
        Atom("linear", ("y",)),
    }
    assert fitted["equations"][0]["local_error"] < 1e-10
    assert Fact("u", "y", "initial") not in fs.graph(fitted["equations"]).support({"y"})
    assert proposal["passes"]["y"]["status"] == "certified"


def test_realized_dependency_must_have_internal_state(monkeypatch):
    r = simulated()
    monkeypatch.setitem(fs.POLICY, "width", 9)
    c = language.interpret(PROMPT + " u must affect y through memory.", r)
    info = geometry(c, r, basis.settings(r, c))
    results = fs.proposals(r, c, info, construct.compile_evidence(c, r), "left")
    assert results["models"]
    for proposal in results["models"]:
        g = fs.graph(proposal["equations"])
        assert Fact("u", "y", "delayed_path") in g.support({"y"})
