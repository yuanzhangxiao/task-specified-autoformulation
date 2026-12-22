"""The graph operator must be causal, coordinate independent and contract aware."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.coupled_revision import equations, numeric, replay
from scripts.protected_rehearsal import shapes, wiring
from tests.test_coupled_revision_rank import _task
from tests.test_coupled_revision_system import term, transport


def fixture():
    obj = shapes.Study(**vars(_task()))
    obj.team.law.levels[-2:] = ["u", "b"]
    obj.team.law.ports = [
        replace(p, sources=(p.sources[0], n))
        for p, n in zip(obj.team.law.ports, ["u", "b"], strict=True)
    ]
    obj.record.update(
        {
            "graph_scope": "structural",
            "equations": {},
            "layout": {"inputs": ["u", "b"], "initial": ["height"]},
            "initials": {"latent": 0, "height": "measured"},
            "origin": {"public": "id"},
            "artifact_sha256": "name",
            "method": "opaque",
            "dependencies": {"height": ["height", "latent"], "latent": ["latent", "u"]},
        }
    )
    proof = {
        "contract": {
            "required": [[["u", "height", "delayed_path"]]],
            "excluded": [],
            "targets": ["height"],
            "scope": "controlled",
        },
        "public": "id",
        "witnesses": [],
        "interpretation": "exact",
        "probability": None,
    }
    route = {"kind": "direct", "driver": "b", "scale": 1.0, "port": 0}
    return obj, proof, route


def test_path_recomputed_and_fail_closed():
    s, proof, d = fixture()
    assert (
        wiring.admissible(s.team, s.record, proof, d, "height")["paths"]
        == "represented"
    )
    proof["contract"]["excluded"] = [["b", "height", "path"]]
    with pytest.raises(ValueError, match="graph audit"):
        wiring.admissible(s.team, s.record, proof, d, "height")
    with pytest.raises(ValueError, match="Duplicated"):
        wiring.declaration(s.team, s.record, d | {"driver": "u"})
    with pytest.raises(ValueError):
        wiring.declaration(s.team, s.record, d | {"driver": "height"})
    assert not wiring.port_check(transport(), 0)
    assert not wiring.port_check(
        replace(s.team, contract=replace(s.team.contract, stores=(0,))), 0
    )
    with pytest.raises(ValueError):
        wiring.port_check(s.team, -1)


@pytest.mark.parametrize("kind", wiring.KINDS)
def test_graph_changes_drive_declared_rate_and_replay(kind):
    s, proof, d = fixture()
    link = d | {"kind": kind}
    start = (
        [0.5] if kind == "direct" else [0.5] * (wiring.size(kind) - 1) + [np.log(0.5)]
    )
    original = s.team.initial()
    team = wiring.extend(s.team, s.rows, link, start)
    m = wiring.convert(s.team.law, original, kind, start)
    assert wiring.convert(s.team.law, m, kind, None) == original
    assert (
        wiring.admissible(s.team, s.record, proof, link, "height")["paths"]
        == "represented"
    )
    assert team.structural(m)["support"]
    ch = numeric.replay(team, m, 4)
    before = numeric.replay(s.team, original, 4)
    assert np.max(abs(ch.y - before.y)) > 0.01
    np.testing.assert_allclose(ch.y[::61], before.y[::61])
    assert equations.describe(team.law, m)["signals"][-1] == "@input_scaled"
    np.testing.assert_allclose(
        np.vstack(replay.alternative(team.law, m, 4)), ch.y, atol=2e-8
    )
    bad = wiring.convert(s.team.law, original, kind, [0.0] * len(start))
    assert not team.structural(bad)["support"]
    np.testing.assert_allclose(numeric.replay(team, bad, 4).y, before.y, atol=1e-12)
    if kind != "direct":
        assert all(a.start[-1] == 0 for a in team.law.schedules)
        assert len(team.law.levels) == len(s.team.law.levels) + 2


def test_term_axes_survive_embedding_and_a_portable_filter_needs_no_output_trace():
    s, _, d = fixture()
    d = d | {"kind": "lag"}
    q = term("T") | {"axes": [[2, 0.0, 1.0]] * 2}
    old = {"point": [1.0, 0.3], "terms": [q]}
    inputs = [{"inputs": r["inputs"]} for r in s.rows]
    new = wiring.extend(s.team, inputs, d, [0.0, 0.0])
    model = wiring.convert(s.team.law, old, "lag", [0.0, 0.0])
    assert model["terms"][0]["axes"][0][0] == 3
    assert wiring.convert(s.team.law, model, "lag", None) == old
    np.testing.assert_array_equal(
        numeric.replay(new, model, 2).y, numeric.replay(s.team, old, 2).y
    )
    model["terms"][0]["axes"][0][0] = 2
    with pytest.raises(ValueError, match="frozen"):
        new.check(model)
