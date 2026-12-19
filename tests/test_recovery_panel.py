"""Exercise both recovery branches on an unrelated small training problem."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import recovery_admission as verify
from scripts import recovery_branches as branches
from scripts import recovery_envelope as envelope
from scripts import recovery_polish as polish
from scripts import recovery_search as search
from scripts import run_recovery_panel as panel
from scripts.protected_response import _engine
from tests.test_candidate_fitting import _case


def test_rare_lag_and_exact_jacobian(tmp_path):
    c, s, t = _case()
    before = deepcopy(s)
    (control, parent), (tag, spec) = search.alternatives(c, t, s, 100)
    assert parent == before == s and control == "original" and tag == "memory-1"
    e = _engine(c, spec, t, 100, 2)
    first = search.scan(e, spec["formula"]["parameters"], tmp_path)
    assert first == search.scan(e, spec["formula"]["parameters"], tmp_path)
    assert len(first["history"]) == 5
    with pytest.raises(ValueError, match="Upstream"):
        search.scan(e, spec["formula"]["parameters"] | {"a": 0.45}, tmp_path)
    point = spec["formula"]["parameters"] | {"revisionGain0": 0.5}
    obj = polish.Objective(e, point)
    z = np.zeros(len(obj.units))
    d = np.linspace(0.3, 1.2, len(z))
    delta = 1e-6 * d
    adj = obj.evaluate(z, True) @ d
    numeric = (obj.evaluate(z + delta) - obj.evaluate(z - delta)).ravel() / 2e-6
    assert adj == pytest.approx(numeric, abs=2e-7)
    with pytest.raises(ValueError, match="Two starts"):
        obj.solve(2, 5)
    for i in (0, 1):
        shot = branches._solve(e, point, i)
        assert shot["success"]
        assert shot["objective"] < np.sum(obj.evaluate(z) ** 2)


def test_envelope_keeps_each_event_and_rejects_failed_attempt():
    c, s, t = _case()
    e = _engine(c, s, t, 100, 4)
    design = search.profile_recovery.Profile(e)
    errors = design.error(e.vector(s["formula"]["parameters"]))[0]
    reference = {
        "events": {
            r.trajectory_id: {"y": float(np.mean(errors[a.start + 1 : a.stop] ** 2))}
            for r, a in zip(e.rows, design.slices, strict=True)
        }
    }
    reference["nmse"] = np.mean([x["y"] for x in reference["events"].values()])
    reference["per_target"] = {"y": reference["nmse"]}
    shots = [
        envelope.solve(search.profile_recovery.Profile(e), reference, i)
        for i in range(2)
    ]
    assert shots[0]["initial"] != shots[1]["initial"]
    for shot in shots:
        err = design.error(e.vector(shot["parameters"]))
        assert max(abs(err.ravel())) < 1e-4
        assert set(shot["conditional_on"]) == set(e.keys) - set(design.names)
    with pytest.raises(ValueError, match="scalar"):
        envelope.solve(design, reference, 4)
    assert verify.attempt(e, {"failure": "unstable"}, 0)["violations"] == ["unstable"]


def test_distinct_starts_replay_and_protection_are_required():
    row = {
        "start": 0,
        "shot": {"parameters": {"x": 1}},
        "report": {"fit": {"parameters": {"x": 1}}},
        "interval": {"reasons": []},
        "terminal_matches": True,
        "training_nmse": 1.0,
        "score": 2.0,
        "objective": 3.0,
        "initial": {"x": 0},
    }
    sibling = row | {"start": 1, "initial": {"x": 1}}
    assert verify.agree([row, sibling])
    for change in (
        {"initial": {"x": 0}},
        {"score": 2.12},
        {"violations": ["lost event"]},
        {"terminal_matches": False},
        {"interval": {"reasons": ["negative"]}},
        {"shot": {"parameters": {"x": 1.1}}},
        {"objective": float("nan")},
    ):
        assert not verify.agree([row, sibling | change])


def test_keep_forecast_unless_both_metrics_improve(tmp_path):
    prior = {"nmse": 0.2, "events": {"a": {"y": 0.3}, "b": {"y": 0.1}}}
    a = {
        "model": {"fit": {"parameters": {"x": 0}}},
        "reasons": [],
        "nmse": 0.1,
        "worst": 0.31,
    }
    arms = {
        "a": a,
        "b": a | {"nmse": 0.21, "worst": 0.25},
        "c": a | {"reasons": ["domain"]},
    }
    assert panel.choose(arms, prior) is None
    assert panel.choose(arms, None) == "a"
    assert panel.choose(arms | {"d": a | {"worst": 0.29}}, prior) == "d"
    with pytest.raises(ValueError, match="Separate"):
        panel.run(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="positive"):
        panel.run(tmp_path / "new", tmp_path / "src", 0)


def test_signed_gain_projection_requires_distinct_informative_events():
    from scripts import recovery_response as rr

    c, s, t = _case()
    c["required_paths"] = [
        {"source": "u", "target": "y", "kind": "path", "requirement_id": "path_1"}
    ]
    e = _engine(c, s, t, 100, 4)
    assert not rr.directions(rr.Profile(e))
    t.append(
        deepcopy(t[-1])
        | {"trajectory_id": "train_3", "targets": {"y": [3, 6.5, 10.0, 11.0]}}
    )
    t[-1]["inputs"]["u"] = [0, 2, 0, 0]
    e = _engine(c, s, t, 100, 4)
    profile = rr.Profile(e)
    assert rr.directions(profile) == [("u", "y", 1)]
    shot = rr.project(e, s["formula"]["parameters"] | {"b": -0.2}, False)
    (effect,) = shot["directions"]
    assert effect["before"] < 0 < effect["after"]
    assert shot["parameters"]["b"] == pytest.approx(2.0)
    assert shot["conditional_on"] == ["c"]
    # Independent constraints can overrule the least squares optimum.
    extra = np.zeros((1, len(profile.ids)))
    extra[0, profile.names.index("b")] = 1
    constrained = profile.solve(
        s["formula"]["parameters"], constraints=(extra, np.array([3.0]))
    )
    assert constrained["parameters"]["b"] == pytest.approx(3.15)
    t[-1]["targets"]["y"] = [3, 2.5, 2, 3]
    assert not rr.directions(rr.Profile(_engine(c, s, t, 100, 4)))


def test_fixed_gate_and_binding(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Unknown"):
        panel.run(tmp_path / "new", tmp_path / "old", policy="misspelled")
    monkeypatch.setattr(
        branches.matched_locks.receipts,
        "_index",
        lambda _: ({}, {"choices": {"case": "a"}}),
    )
    monkeypatch.setattr(branches, "sealed_read", lambda _: {"artifact_sha256": "b"})
    with pytest.raises(ValueError, match="Unbound source"):
        branches.menu(tmp_path, "case")
    c, s, t = _case()
    e = _engine(c, s, t, 100, 4)
    monkeypatch.setattr(
        verify.checks.fit, "analyze_support", lambda *_: {"fixed": {"c": 0}}
    )
    with pytest.raises(ValueError, match="Frozen"):
        verify.attempt(e, {"parameters": s["formula"]["parameters"]}, 0)
