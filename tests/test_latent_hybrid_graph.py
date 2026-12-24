"""Single hidden response revisions must obey the same evidence as the parent."""

from __future__ import annotations

from dataclasses import replace
from math import log

import numpy as np
import pytest

from scripts.coupled_revision import numeric
from scripts.latent_hybrid import fit, graph, screen
from tests.test_protected_rehearsal_wiring import fixture


def sample():
    s, proof, _ = fixture()
    s.record["layout"]["auxiliaries"] = []
    m = s.team.initial()
    panel = screen.screen(s, proof, m, 4)
    return s, proof, m, panel


def test_unknown_forbidden_and_redundant_states():
    study, proof, _, panel = sample()
    assert panel["existing"] == [
        {
            "driver": "u",
            "target": "height",
            "state": "latent",
            "driver_sign": 1,
            "effect_sign": 1,
            "sign": 1,
            "decay_time": 1,
        }
    ]
    assert all(o["link"][0] != "u" for o in panel["offers"])
    for source, target, sign in [
        ("u", "height", 1),
        ("b", "height", True),
        ("b", "height", 0),
        ("future", "height", 1),
        ("height", "other", 1),
    ]:
        with pytest.raises(ValueError):
            graph.declaration(study.record, proof, graph.Link(source, target, sign))
    link = graph.Link("b", "height", 1)
    assert not graph.declaration(study.record, proof, link)["missing"]
    proof["contract"]["excluded"] = [["b", "height", "path"]]
    with pytest.raises(ValueError, match="contradiction"):
        graph.declaration(study.record, proof, link)


def test_inherited_infeasible_exact_warning_is_not_a_license_to_break_a_real_clause():
    s, proof, _, _ = sample()
    proof.update(
        interpretation="conditional_exact_interpolation", witnesses=[{"any_of": []}]
    )
    link = graph.Link("b", "height", -1)
    assert graph.declaration(s.record, proof, link)["obstructions"]
    proof["interpretation"] = "absolute_error"
    with pytest.raises(ValueError):
        graph.declaration(s.record, proof, link)
    proof["interpretation"] = "conditional_exact_interpolation"
    proof["witnesses"].append({"any_of": [["unknown", "height", "path"]]})
    with pytest.raises(ValueError):
        graph.declaration(s.record, proof, link)


def test_exponential_response_to_linear_ramp_restarts_each_event():
    rows = [{"time": [0, 0.3, 2.0]}, {"time": [2, 3]}]
    values = screen.exposures(
        np.array([0.0, 0.3, 2.0, 1.0, 1.0]), rows, np.array([1.0])
    )[:, 0]
    np.testing.assert_allclose(
        values, [0.0, 0.3 - 1 + np.exp(-0.3), 1 + np.exp(-2), 0.0, 1 - np.exp(-1)]
    )
    with pytest.raises(ValueError):
        screen.exposures(np.ones(4), rows, np.array([1.0]))
    with pytest.raises(ValueError):
        screen.exposures(np.ones(5), rows, np.array([0.0]))


@pytest.mark.parametrize("source", ["height", "b"])
def test_joint_simulation_signed_derivatives_and_no_future_targets(source):
    s, _, m, panel = sample()
    offer = next(x for x in panel["offers"] if x["link"][0] == source)
    a = graph.extend(s.team, m, s.rows, offer)
    assert a.structural(a.initial())["support"]
    scales = fit.parameters(offer, panel["times"])[0]
    engine = numeric.Engine(a.law, 4, a.law.free, scales)
    y, j = engine()
    for k, step in enumerate(np.eye(2) * 1e-5):
        finite = (engine(step)[0] - engine(-step)[0]) / 2e-5
        np.testing.assert_allclose(finite, j[:, :, k], rtol=1e-5, atol=2e-8)
    no_answers = [{k: v for k, v in q.items() if k != "targets"} for q in s.rows]
    b = graph.extend(s.team, m, no_answers, offer)
    np.testing.assert_array_equal(numeric.replay(b, b.initial(), 4).y, y)
    bad = a.initial()
    bad["point"][-2] *= -1
    with pytest.raises(ValueError):
        a.structural(bad)
    bad = a.initial()
    bad["point"][0] += 0.5
    with pytest.raises(ValueError):
        a.structural(bad)


def test_clock_scaling_and_grid_guard():
    s, proof, m, panel = sample()
    trial = panel["offers"][0]
    grid = {"fit": 4, "check": 8, "fine": 16}
    r = fit.evaluate(s, proof, m, grid, s.review(m, grid), trial, panel["times"])
    assert 0 < r["optimum"]["calls"] <= fit.EVALUATIONS
    assert r["optimum"]["active"] and len(r["checks"]) == 3
    assert r["checks"][0]["nmse"] < panel["proxy_nmse"]
    assert any(x["issues"] for x in r["checks"])
    a = graph.extend(s.team, m, s.rows, trial)
    clock = [row | {"time": (np.array(row["time"]) * 50).tolist()} for row in s.rows]
    b = graph.extend(s.team, m, clock, trial | {"tau": trial["tau"] * 50})
    np.testing.assert_allclose(
        numeric.Engine(a.law, 4)().y, numeric.Engine(b.law, 4)().y, atol=1e-10
    )
    with pytest.raises(ValueError):
        graph.extend(s.team, m, [clock[0], *s.rows[1:]], trial)
    fixed = replace(s.team, contract=replace(s.team.contract, fixed_decay=True))
    with pytest.raises(ValueError):
        graph.extend(fixed, m, s.rows, trial)


def test_keep_negative_hypothesis_negative():
    offer = {"gain": -0.2, "tau": 2.0, "link": ["b", "height", -1]}
    s, lo, hi = fit.parameters(offer, [1.0, 2.0, 4.0])
    np.testing.assert_allclose(s * lo + [-0.2, log(2)], [-0.8, 0], atol=1e-12)
    np.testing.assert_allclose(s * hi + [-0.2, log(2)], [0, log(4)], atol=1e-12)
    with pytest.raises(ValueError):
        fit.parameters(offer | {"gain": 1}, [1.0, 4.0])


def test_convert_hidden_memory_to_original_units():
    from autoformalism.research.integrated_forecast import inputs
    from scripts.latent_hybrid.explain import transfer

    s, _, m, panel = sample()
    offer = next(o for o in panel["offers"] if o["link"][0] == "height")
    events = [inputs(row) for row in s.rows]
    obj = graph.extend(s.team, m, events, offer)
    check = transfer(obj.law, events, "height", "@exposure", "height")
    assert check["time_constant"] == pytest.approx(offer["tau"])
    assert check["scale"] == pytest.approx(offer["scale"])
    assert check["origin"] == pytest.approx(offer["center"])
    assert check["direct_slope"] == pytest.approx(offer["gain"] / offer["scale"])
    assert transfer(obj.law, events, "u", "latent", "height") is None
