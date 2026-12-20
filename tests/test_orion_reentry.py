"""Analytic checks on the public signed loop extension."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.orion_feedback.data import Event
from scripts.orion_reentry import clock


@pytest.fixture(params=["v3", "v4"])
def loop(request):
    family = request.param
    p = np.asarray(
        clock.FAMILIES[family].search.initial(
            1.5 if family == "v3" else False, -1.0, None
        )
    )
    return family, np.r_[p, 0.0]


def events():
    t = np.linspace(0.0, 5.0, 73)
    return [Event(t, np.sin(1.3 * t), np.full_like(t, b)) for b in [-0.25, 0.75]]


def test_nested_and_steady_clock(loop):
    family, p = loop
    u = 0.77
    original = clock.LOOPS[family]
    z = [0.14, 0.45, 0.08, 0.15]
    assert original.field(z, u, p[:-1]) == clock.field(z, u, p, family)
    for e in events():
        np.testing.assert_allclose(
            clock.replay(e, p, family, 4)[:, -1],
            original.replay(e, p[:-1], 4),
            atol=1e-12,
        )
    p[-1] = 1.0
    z[0] = np.tanh(p[9] * u) / p[9]
    np.testing.assert_allclose(
        original.field(z, u, p[:-1]), clock.field(z, u, p, family)
    )


def test_shared_contrast_and_analytic_derivatives(loop):
    family, p = loop
    p[-1] = -0.7
    data = events()
    y0, y1 = [clock.checked(e, p, family)[0] for e in data]
    np.testing.assert_allclose(y1 - y0, np.exp(-p[1] * data[0].t), atol=1e-10)
    solver = clock.Rollout(data, family)
    y, j = solver.evaluate(p)
    ref = np.concatenate([clock.replay(e, p, family, 2)[1:, -1] for e in data])
    np.testing.assert_allclose(y, ref, atol=1e-11)
    for i in [0, 9, 10, 11, -1]:
        h = 1e-6
        q = deepcopy(p)
        q[i] += h
        plus = solver.evaluate(q)[0]
        q[i] -= 2 * h
        minus = solver.evaluate(q)[0]
        np.testing.assert_allclose(
            j[:, i], (plus - minus) / (2 * h), atol=2e-7, rtol=2e-6
        )


def test_sensitivity_requires_a_distinct_direction():
    from scripts.orion_reentry.review import project

    j = np.eye(5)
    assert project(j, [0, 1, 2, 3])["separated"]
    j[:, -1] = j[:, 1] + 2 * j[:, 0]
    assert not project(j, [0, 1, 2, 3])["separated"]


def test_no_regression_and_abstention():
    from scripts.orion_reentry.review import select

    def trial(loss):
        return {
            "stress": {"risk": loss},
            "audit": {
                "nmse": loss,
                "events": [0.02, 0.2],
                "gain_effect": 0.03,
                "sensitivity": {"separated": True},
            },
        }

    d = {"original": trial(0.10), "refit": trial(0.09), "edit": trial(0.08)}
    assert select(d)["slots"]["automatic"] == "edit"
    d["edit"]["audit"]["events"][0] = 0.04
    assert select(d)["rejections"] == ["protected_event"]
    d["edit"] = trial(0.087)
    assert select(d)["slots"]["automatic"] == "refit"
    d["refit"] = {"failure": "unresolved"}
    d["edit"]["audit"]["sensitivity"]["separated"] = False
    assert select(d)["slots"]["automatic"] == "original"
    d["edit"] = {"failure": "test"}
    assert select(d)["slots"]["edit"] is None


def test_signed_renaming_and_forecast_guard(loop):
    from scripts.orion_feedback.model import _seal
    from scripts.orion_reentry import model

    family, p = loop
    p[-1] = 0.5
    trial = {
        "audit": {"nmse": 0.04},
        "optimizer": {"point": p.tolist(), "converged": False},
    }
    prior = _seal(
        {
            "target": "blue",
            "input": "yellow",
            "structure": {},
            "orientation": [1, -1],
            "scales": {
                "input": 1.0,
                "input_origin": 0.0,
                "output": 1.0,
                "output_origin": 0.0,
                "time": 1.0,
            },
        }
    )
    export = model._export(prior, family, trial, "edit")
    e = events()[0]
    q = {
        "inputs": {"yellow": e.u.tolist()},
        "initial": {"blue": 0.2},
        "time": e.t.tolist(),
        "auxiliaries": {},
        "covariates": {},
    }
    y = model.predict(export, q)["blue"]
    renamed = deepcopy(export)
    renamed.update(input="first", target="second")
    renamed.pop("artifact_sha256")
    r = q | {"inputs": {"first": e.u.tolist()}, "initial": {"second": 0.2}}
    assert y == model.predict(_seal(renamed), r)["second"]
    assert y[0] == 0.2
    with pytest.raises(ValueError, match="schema"):
        model.predict(export, q | {"targets": {"blue": y}})
    export["parameters"][clock.GAIN] = 1.0
    with pytest.raises(ValueError, match="Unverified"):
        model.predict(export, q)


def test_numerical_subproblem(loop):
    from scripts.orion_reentry import review

    family, p = loop
    sim = clock.Rollout(events(), family)
    a = review.optimize(sim, p, [0, 2], limit=4)
    b = review.optimize(sim, p, [0, 2, len(p) - 1], limit=4)
    assert a["evaluations"] <= 4 and b["evaluations"] <= 4
    assert a["point"][-1] == 0
    assert a["optimizer_loss"] <= sim.loss(p) + 1e-12
    assert b["optimizer_loss"] <= sim.loss(p) + 1e-12


def test_omission_scoring_keeps_all_denominators():
    from scripts.orion_reentry.panel import metrics, stats
    from scripts.orion_reentry.review import ARMS

    good = metrics([0, 1, 2, 3], [20, 1, 2, 3], [20, 2, 1, 3], 2.0)
    assert good == {"nmse": pytest.approx(1 / 6), "timing": pytest.approx(1 / 6)}
    values = stats(
        [{k: good.copy() for k in ARMS}, {k: {"failure": "abstain"} for k in ARMS}]
    )
    assert values["edit"]["covered"] == 1 and values["automatic"]["expected"] == 2
    assert values["edit"]["mean"] is None
    with pytest.raises(ValueError, match="start"):
        metrics([0, 1], [0, 2], [1, 2], 1.0)


def test_changed_evidence_no_resume_or_forecast(tmp_path):
    from scripts.orion_probe.fixture import PROMPT
    from scripts.orion_reentry import fit, predict, verify

    rows = [
        {
            "inputs": {"control": [0.0, 1.0, 0.0, 1.0, 0.0]},
            "targets": {"reading": [1.0, 2.0, 3.0, 4.0, 5.0]},
            "trajectory_id": f"train_{i:03d}",
            "time": [0.0, 1.0, 2.0, 3.0, 4.0],
            "auxiliaries": {},
            "covariates": {},
        }
        for i in range(3)
    ]
    d = fit(PROMPT, rows, checkpoint=tmp_path)
    assert d["scientific_assessment"] == "unresolved" and "abstain" in d
    assert verify(PROMPT, rows, checkpoint=tmp_path) == d
    assert fit(PROMPT, rows, checkpoint=tmp_path) == d
    with pytest.raises(ValueError):
        predict(d, {})
    rows[0]["targets"]["reading"][3] = 0.23
    with pytest.raises(ValueError, match="plan"):
        verify(PROMPT, rows, checkpoint=tmp_path)
    with pytest.raises(ValueError, match="differs"):
        fit(PROMPT, rows, checkpoint=tmp_path)


def test_checkpoint_links(tmp_path, monkeypatch, loop):
    from scripts.orion_feedback.data import prepare, start_evidence
    from scripts.orion_feedback.model import _seal
    from scripts.orion_reentry import model
    from scripts.orion_selection.phase import _oriented

    family, p = loop
    rows = [
        {
            "inputs": {"signal": e.u.tolist()},
            "targets": {"sensor": clock.checked(e, p, family)[0].tolist()},
            "time": e.t.tolist(),
            "trajectory_id": str(i),
            "auxiliaries": {},
            "covariates": {},
        }
        for i, e in enumerate(events())
    ]
    _, _, s, raw = prepare(rows)
    d, orient = _oriented(raw)
    base = _seal(
        {
            "protocol": clock.FAMILIES[family].VERSION,
            "equations": clock.equations(family, False),
            "route": "stable",
            "input": "signal",
            "target": "sensor",
            "scales": s,
            "orientation": orient,
            "converged": False,
            "parameters": dict(
                zip(clock.LOOPS[family].NAMES, p[:-1].tolist(), strict=True)
            ),
            "training_nmse": 0.2,
            "structure": {"contrast": start_evidence(d)},
        }
    )
    monkeypatch.setattr(model.cold, "scope", lambda *_: ({"mode": "whole"}, {}))
    monkeypatch.setattr(model, "_parents", lambda *_: ({family: "abc"}, family, base))

    class Fake:
        def __init__(self, *args):
            pass

        def attempt(self, start, arm):
            if arm == "edit":
                return {"failure": "missing"}
            return {
                "optimizer": {"point": start.tolist(), "converged": False},
                "audit": {"nmse": 0.2},
                "stress": {"risk": 0.2},
            }

    monkeypatch.setattr(model.review, "Compare", Fake)
    original = model.fit("synthetic", rows, checkpoint=tmp_path)
    assert original["slots"]["automatic"] == "original"
    monkeypatch.setattr(model.review, "Compare", None)
    assert model.verify("synthetic", rows, checkpoint=tmp_path) == original
    assert model.fit("synthetic", rows, checkpoint=tmp_path) == original
    for key in ["edit", "refit"]:
        (tmp_path / f"{key}.json").write_bytes(
            (tmp_path / "original.json").read_bytes()
        )
    with pytest.raises(ValueError, match="Wrong parent"):
        model.verify("synthetic", rows, checkpoint=tmp_path)
