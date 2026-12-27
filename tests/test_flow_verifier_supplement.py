"""A projected target and an observation law should receive the same scrutiny."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.feedback_paths import audit
from scripts.flow_verifier import observation, readout, response, supplement, verify
from tests.test_flow_verifier_clamp import panel, system
from tests.test_flow_verifier_observation import declared, level
from tests.test_flow_verifier_response import Q


def case():
    t = panel()
    _, sch = system(t)
    s = declared(t, 1)
    p = audit.Profile(("z1",), {("u1", "z1"), ("z1", "y1"), ("u1", "y1")}, {}, None, [])
    r = replace(level(t), profile=p)
    field = observation.Field.bind(s, t.data.mesh, r)
    first = observation.solve(
        field, *observation.kernels(field, ("z1",)), sch, "y1", s.fine
    )[0]
    x = first.values[[1, 0]]
    for row, y in zip(t.rows, x, strict=True):
        row["targets"]["position"] = y.tolist()
    cmp = response.Comparison.build(t, Q, 0, 0)
    return t, verify.Fit(r, x[:, None, :], None, None, ()), cmp, s


def test_common_readout_replaces_only_attribution():
    t, m, cmp, s = case()
    expected = response.attribute(
        m.r, Q, cmp, None, t.data.mesh, None, m.predictions[:, 0]
    )
    original = verify.apply_role(Q, expected) | {"citation": "L4"}
    ctx = SimpleNamespace(steps={Q: cmp})
    assert original["status"] == "unresolved"
    revised, charts = supplement.update(original, ctx, t, m, s)
    assert revised["status"] == "consistent"
    assert revised["evidence"]["actors"] == ["z1"]
    assert revised["evidence"]["numerics"][0]["issues"] == ["", "", ""]
    assert charts[0]["labels"] == ["control", "ordinary", "z1"]
    assert charts[0]["index"] == list(range(61))
    invalid = original | {"evidence": expected | {"reproduced": 0}}
    with pytest.raises(ValueError, match="evidence changed"):
        supplement.update(invalid, ctx, t, m, s)
    unchanged = {"kind": "path"}
    assert supplement.update(unchanged, ctx, t, m, s) == (unchanged, None)
    assert (
        readout.attribute(t, m, Q, replace(cmp, unmatched=True), s)["status"]
        == "unresolved"
    )
    other = replace(m, r=level(t))
    assert readout.attribute(t, other, Q, cmp, s)["status"] == "unresolved"


def test_numerical_issue_does_not_count_as_a_physical_conflict():
    a = observation.Paths(np.zeros((3, 4)), ("", "", ""))
    reference = np.array([[0, 0, 0, 0], [0, 0, 0, 0.02]])
    item = observation.compare(a, a, 1, 8, reference)
    assert readout._step_result(item, 2, None, 1, 1) == {
        "pass": False,
        "reason": "changed_response",
    }
    detail = readout.agreement(item, reference, 1)
    assert detail["time_index"] == [0, 3]
    assert detail["max_change"] == [0, 0.02]
    assert detail["allowed"][1] < 0.02


def test_reselection_cannot_modify_comparison_pool():
    scope = {"qualified": ["a"], "band": 0.05, "reference": {"key": "a", "loss": 0.01}}
    x = {"declared": scope, "complete": scope}
    supplement.unchanged(x, x)
    for k, v in [("qualified", ["a", "b"]), ("reference", {"key": "a", "loss": 0})]:
        with pytest.raises(ValueError, match="Different"):
            supplement.unchanged(x, x | {"declared": scope | {k: v}})


def test_public_readout_loader_roundtrips_sealed_source(tmp_path, monkeypatch):
    from scripts.formal_evaluation import identity as ids

    monkeypatch.setattr(supplement.run, "load", lambda *_: ({}, {}))
    folder = tmp_path / supplement.FOLDER
    folder.mkdir()
    manifest = ids.write(folder / "method.json", supplement.method())[ids.DIGEST]
    pin = ids.write(folder / "index.json", {"method": manifest, "jobs": {}})[ids.DIGEST]
    ids.write(folder / "repeated.json", {"repeat": pin, "masked": 0, "reversed": True})
    assert supplement.load(tmp_path, pin) == ({}, {}, {})
    monkeypatch.setattr(supplement, "method", lambda: {"wrong": 1})
    with pytest.raises(ValueError, match="method"):
        supplement.load(tmp_path, pin)
