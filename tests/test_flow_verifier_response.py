"""A successful sampled return needs a witness in the fitted realization."""

from dataclasses import replace

import numpy as np

from scripts.feedback_paths import audit, integrate
from scripts.flow_verifier import actors, clamp, response
from scripts.flow_verifier.language import Claim
from tests.test_flow_verifier_clamp import panel, system

Q = Claim("opposing_recovery", "u1", "y1", "internal")


def test_same_state_carries_each_compensation():
    steps = [{"established": 1}, {"established": -1}]
    yes, no = {"pass": True}, {"pass": False}
    result = response.combine(steps, {"a": [yes, no], "b": [no, yes]}, False)
    assert result["basis"] == "different_actors" and result["status"] == "unresolved"
    assert response.combine(steps, {"c": [yes, yes]}, False)["status"] == "consistent"
    assert response.combine(steps, {"c": [yes, yes]}, True)["status"] == "unresolved"


def test_attribution_from_replayed_samples():
    t = panel()
    f, s = system(t)
    p = np.ones(5) * t.data.info["duration"]
    x = integrate.Integrator(f, t.data.mesh, integrate.FINE).run(p)[0]
    x = np.column_stack((np.zeros(2), x[0].reshape(2, -1) * t.data.mesh.unit[0]))
    for r, y in zip(t.rows, x, strict=True):
        r["targets"]["position"] = y.tolist()
    ob = response.Comparison.build(t, Q, 0.0, 0.0)
    r = actors.Realization(
        audit.Profile(f.model.z, f.model.edges, {}, None, []),
        ("y1",),
        f.model,
        tuple(p),
        frozenset(),
        None,
    )
    out = response.attribute(r, Q, ob, f, t.data.mesh, p, x)
    assert out["status"] == "consistent" and out["actors"] == ["z1"]
    g = response.matched_features(s.pairs[0], x, t.rows[0]["time"], 0.0)
    assert g["raw"] == g["adjusted"] and g["raw"]["fraction"] > 0.999
    assert (
        response.attribute(r, Q, replace(ob, unmatched=True), f, t.data.mesh, p, x)[
            "status"
        ]
        == "unresolved"
    )
    assert (
        response.attribute(r, Q, ob, None, t.data.mesh, p, x)["status"] == "unresolved"
    )
    assert (
        response.attribute(
            r, Q, response.Comparison(None, (), True), f, t.data.mesh, p, x
        )["status"]
        == "unresolved"
    )
    noisy = response.Comparison.build(t, Q, 1.0, 5.0)
    assert (
        response.attribute(r, Q, noisy, f, t.data.mesh, p, x)["basis"]
        == "measurement_or_matching"
    )
    assert isinstance(ob.schedule, clamp.Schedule)
