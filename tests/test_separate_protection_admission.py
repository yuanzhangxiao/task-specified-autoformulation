from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.graph_completion import offers
from scripts.information_revision import resolution
from scripts.robust_transfer import backup, menu
from scripts.robust_transfer.surgery import Seed
from scripts.separate_protection import admission, safety
from tests.test_graph_completion_numeric import artificial


def route(p, q):
    return {
        "mode": "combined",
        "primary": backup.name(q),
        "selected": q,
        "alternatives": [],
        "supported": menu.supported(p, q),
    }


def known():
    """A causal model with one non-constant hidden driver and an imperfect seed."""
    p, g, _ = artificial()
    good = replace(g, flows=(*g.flows[:3], offers.process("z1", ("u2",)), g.flows[-1]))
    exact = Seed(
        asdict(good),
        [float(0.14 / p.data.data.mesh.unit[0]), 0.09, 0.15, -0.11, 0.18, -0.07],
        None,
    )
    seed = replace(exact, theta=[0.13, 0.094, 0.17, -0.094, 0.2, -0.08])
    result = resolution.at(p.data, seed, 1)
    q = {
        "model": seed.model,
        "addition": None,
        "result": result,
        "source": "source",
        "review": resolution.review(p, seed, result),
        "slot": "initial",
    }
    return p, route(p, q), exact


def test_restoration_and_evidence():
    p, before, exact = known()
    ev, why = admission.scope(p, before)
    assert why == "complete"
    study = admission.Review.start(p, before, ev)
    assert study.designs and study.receipt()["split"]["axes"]
    raw = resolution.at(p.data, exact, 1)
    point = study.qualify(raw, "a")
    assert not point["common"] and not point["separate"]
    assert point["point"]["admissible"] and point["probes"] == {}
    duplicate = study.qualify(before["selected"]["result"], "b")
    assert "no_gain" in duplicate["common"]
    bad = study.qualify({"theta": exact.theta, "issues": ["failed"]}, "c")
    assert bad["common"] == ["numerics"]
    problem = deepcopy(point)
    problem["separate"] = ["time/1"]
    assert admission.choose([problem, duplicate, bad], separate=True) is None
    assert admission.choose([problem, duplicate], separate=False) == point["point"]
    assert admission.choose([point], separate=True) == point["point"]
    assert admission.adequate(
        {"S": 0, "nmse": 0, "D": 0}, {"captured": 2, "informative": 2}
    )
    assert not admission.adequate(
        {"S": 0, "nmse": 0, "D": 0}, {"captured": 0, "informative": 2}
    )


def test_prior_constraints_and_supported_replay():
    p, before, exact = known()
    first = before["selected"]
    assert admission.scope(p, route(p, None))[1] == "outside_ode_scope"
    with pytest.raises(ValueError, match="support"):
        admission.scope(p, before | {"supported": not before["supported"]})
    with pytest.raises(ValueError, match="Changed"):
        admission.scope(p, before | {"primary": "bad"})
    for field, value, reason in (
        ("source", "terminal", "tied_offset"),
        ("held", ["y9"], "held_output_or_nonstandard_mesh"),
        ("result", first["result"] | {"factor": 2}, "held_output_or_nonstandard_mesh"),
    ):
        assert admission.scope(p, route(p, first | {field: value}))[1] == reason
    assert (
        admission.scope(replace(p, data=replace(p.data, noisy=True)), before)[1]
        == "uncertain_observations"
    )
    prior = route(p, first | {"removal": {"status": "contributes"}})
    ev, _ = admission.scope(p, prior)
    with pytest.raises(ValueError, match="Missing"):
        admission.Review.start(p, prior, ev)
    p2, _, broken = artificial()
    assert admission.scope(p2, route(p2, broken))[1] == "needs_graph_completion"
    assert admission.scope(p2, route(p2, broken))[0] is None
    row = first | {"initial": {"gain_index": 3}, "deletion": {"active": True}}
    point = first | {"result": resolution.at(p.data, exact, 1)}
    check = safety.amendments(p.data, row, point)
    assert check[0]["indices"] == [3] and check[0]["passed"]
    with pytest.raises(ValueError, match="amendment"):
        safety.amendments(p.data, row | {"initial": {"gain_index": -1}}, point)


def test_probe_guard_and_preserved_certificates(monkeypatch):
    p, before, exact = known()
    ev, _ = admission.scope(p, before)
    study = admission.Review.start(p, before, ev)
    assert all(
        set(x) == set(integrate.inputs(p.data.rows[0])) for x in study.designs.values()
    )
    monkeypatch.setattr(safety, "failures", lambda *a: {"bad": ["sign"]})
    trial = study.qualify(resolution.at(p.data, exact, 1), "slot")
    assert "new_probe_failure" in trial["common"]
    assert admission.choose([trial], separate=False) is None
    a = {
        "verified": True,
        "faces": {"y1": {"verified": True}},
        "growth": {"bounded_on_finite_horizons_in_domain": True},
    }
    assert safety.certificates(a, a) == []
    assert len(safety.certificates(a, {})) == 3


def test_no_direction_reversals_on_an_earlier_capture():
    x = {
        "shape": {
            "rows": [{"captured": True, "signed_at_peak": True, "own_direction": True}],
            "design": [],
            "mse": 0.01,
        },
        "response": {
            "whole": {"pairs": [{"same_direction": True, "energy_recovered": 0.1}]}
        },
    }
    y = deepcopy(x)
    y["shape"]["rows"][0]["own_direction"] = False
    y["response"]["whole"]["pairs"][0]["same_direction"] = False
    assert admission.protections(x, y) == ["winner_sign_0", "lost_direction_0"]
    assert np.isfinite(
        admission.old.measures(
            {
                "result": {"loss": 1, "per_target": [1], "per_event": [1]},
                "shape": {"mse": 0.1},
                "response": {"whole": {"mean_sq_error": 0.1}},
            },
            admission.fit.Reference(1, (1,), 1, 1),
        )["merit"]
    )
