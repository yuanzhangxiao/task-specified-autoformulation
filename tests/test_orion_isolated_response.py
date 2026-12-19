"""Synthetic contract tests for the stricter same-equation control."""

import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import candidate_fitting, integrated_forecast
from scripts import orion_crossfit as joint
from scripts import orion_isolated_response as isolated
from scripts.cross_response import audit, measure, structure
from tests.test_cross_response_projection import controls
from tests.test_orion_crossfit import _fixture


def _ramp(scale, name, seconds):
    """Complete the analytic projection fixture with an integrated envelope."""
    parent, rows = controls(scale=scale, label=name, rate=seconds)
    c, s = parent["contract"], parent["spec"]
    c.update(
        mode="system",
        directions=[],
        requirements=[],
        required_paths=[],
        initialization_mode="common_hidden_preparation",
        auxiliaries=[],
        descriptions={"drive": "controlled ramp"},
        target_domains=dict.fromkeys(c["targets"], "positive"),
    )
    s["evidence"]["assignments"] = []
    parent["layout"] = {
        key: sorted(value)
        for key, value in integrated_forecast.inputs(rows[0]).items()
        if key != "time"
    }
    engine = candidate_fitting._Engine(
        c, s, rows, candidate_fitting.analyze_support(c, s, rows), 0
    )
    parent["fit"]["scales"] = engine.scales
    return structure.bind(parent, s, parent["fit"]["parameters"], "ramp"), rows


@pytest.mark.parametrize("slot", range(4))
def test_only_private_coefficients_move_and_entire_other_output_is_exact(slot):
    model, rows = _fixture(second=True)
    before = deepcopy((model, rows))
    result = isolated.solve(model, rows, slot=slot, max_evaluations=16)
    assert result["status"] == "fitted" and result["diagnostics"]["eligible"]
    assert result["fits"] == 1 and 0 < result["evaluations"] <= 16
    info = result["diagnostics"]
    assert info["witness"][-1] == "y" and info["private"] == ["a", "b"]
    assert info["protected_samples"] == {"q": 12}
    assert info["checks"][info["selected_check"]]["exact"]
    assert (model, rows) == before
    child = result["model"]
    assert child["spec"] == model["spec"]
    for key in ("c", "g"):
        assert child["fit"]["parameters"][key] == model["fit"]["parameters"][key]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert isolated.solve(model, rows, slot=slot, max_evaluations=16) == result
    assert isolated.solve(child, rows)["reason"] == "no clean reversal"


@pytest.mark.parametrize(
    "scale,name,seconds",
    [(1.0, "alpha", 1.0), (200.0, "zeta", 60.0), (0.01, "beta", 0.1)],
)
def test_renamed_rescaled_trajectory_and_unfitted_schedule(scale, name, seconds):
    model, rows = _ramp(scale, name, seconds)
    result = isolated.solve(model, rows, slot=1, max_evaluations=20)
    assert result["status"] == "fitted", result
    candidate = result["model"]
    ref, _ = audit.baseline(model, rows)
    (witness,) = measure.priorities(ref)
    assert witness["target"] == name
    assert audit.assess(candidate, rows, model, ref, witness)["eligible"]
    # A pulse instead of a ramp. Neither the forcing nor outcome enters solve.
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    u = np.array([0.0, 1.0, 0.0, 0.25, 0.0])
    event = integrated_forecast.inputs(rows[0])
    event.update(time=(t * seconds).tolist(), inputs={"drive": u.tolist()})
    (parent,) = integrated_forecast.predict(model, [event])
    (fitted,) = integrated_forecast.predict(candidate, [event])
    assert fitted["position"] == parent["position"]
    integral = np.r_[0.0, np.cumsum(np.diff(t) * (u[:-1] + u[1:]) / 2)]
    np.testing.assert_allclose(
        np.asarray(fitted[name]) / scale, 10 - integral, atol=0.002
    )


def test_zero_gain_does_not_hide_a_structural_path():
    model, rows = _fixture(second=True)
    spec = deepcopy(model["spec"])
    spec["graph"]["sources"]["q"].append("y")
    spec["formula"]["equations"]["q"] += "+coupling*y"
    spec["formula"]["parameters"]["coupling"] = 0.0
    coupled = structure.bind(
        model, spec, model["fit"]["parameters"] | {"coupling": 0.0}, "coupled"
    )
    result = isolated.solve(coupled, rows)
    assert result["diagnostics"]["target"] == "y"
    assert result["status"] == "ineligible"
    assert result["reason"] == "no isolated coordinates"
    assert result["fits"] == result["evaluations"] == 0 and result["model"] is None


def test_hidden_initial_map_and_algebraic_ancestry_can_exclude_a_gain():
    m, rows = _fixture(second=True)
    s = deepcopy(m["spec"])
    g, f = s["graph"], s["formula"]
    g["variable_types"].update(z="differential", r="differential", out="algebraic")
    g["initializers"]["z"] = {
        "mode": "map",
        "public_initials": [],
        "state_initials": [],
    }
    g["initializers"]["r"] = {
        "mode": "map",
        "public_initials": [],
        "state_initials": ["z"],
    }
    g["sources"].update(z=["z"], r=["r"], out=["r"], q=["u", "out"])
    f["initializers"].update(z="b", r="state0_z")
    f["equations"].update(z="-z", r="-r", out="r", q="g*u+out")
    child = structure.bind(m, s, m["fit"]["parameters"], "state_initial_path")
    assert structure.isolated(child, rows, "y") == ["a"]


def test_a_single_changed_protected_bit_vetoes_every_checkpoint(monkeypatch):
    m, rows = _fixture(second=True)
    original = isolated._fixed_predictions

    def corrupt(candidate, events, target):
        traces = original(candidate, events, target)
        if candidate["artifact_sha256"] != m["artifact_sha256"]:
            first = traces["q"][0]
            traces["q"][0] = bytes([first[0] ^ 1]) + first[1:]
        return traces

    monkeypatch.setattr(isolated, "_fixed_predictions", corrupt)
    result = isolated.solve(m, rows, max_evaluations=14)
    assert result["status"] == "unresolved" and result["model"] is None
    checks = result["diagnostics"]["checks"]
    assert checks and all(
        x["violations"] == ["non-nominated forecast changed"] for x in checks
    )


def test_invalid_provenance_and_boundaries():
    m, rows = _fixture(second=True)
    with pytest.raises(ValueError, match="slot"):
        isolated.solve(m, rows, slot=True)
    with pytest.raises(ValueError, match="budget"):
        isolated.solve(m, rows, max_evaluations=0)
    with pytest.raises(ValueError, match="sealed"):
        isolated.solve(m | {"pin": "stale"}, rows)
    forged = structure.bind(
        m, m["spec"], m["fit"]["parameters"] | {"g": 1.001}, "stale"
    )
    with pytest.raises(ValueError, match="frozen"):
        isolated._identity(m, forged, ["a", "b"])
    with pytest.raises(ValueError, match="train"):
        isolated.solve(m, [rows[0] | {"trajectory_id": "val_0"}, *rows[1:]])
    assert isolated.solve(m, rows, max_evaluations=1)["status"] == "unresolved"
    rows[-1]["inputs"]["d"][1] = 3
    blocked = isolated.solve(m, rows)
    assert blocked["status"] == "ineligible" and blocked["evaluations"] == 0


def test_budgeted_correction_recovers_a_near_miss_without_moving_the_companion():
    model, rows = _fixture(second=True)
    e = joint._engine(model, rows)
    report, _ = audit.baseline(model, rows)
    witness = measure.priorities(report)[0]
    private = structure.isolated(model, rows, witness["target"])
    e.free &= np.array([k in private for k in e.keys])
    seed = e.replay({"parameters": model["fit"]["parameters"]})
    reference = candidate_fitting._describe(e, *seed)
    geom = isolated._Target(
        e, reference, joint._predictions(seed[1], e.names), 0, witness
    )
    search = joint._Search(e, reference, geom, 0, 10, Counter())
    search.history.append(search.evaluate(search.initial))
    x = search.initial.copy()
    # Forecast at 77.5% of the observed response passes the curve RMSE guard
    # but fails the 20% error bound at the measured maximum.
    x[e.keys.index("b")] = 1.55
    search.history.append(search.evaluate(x))
    assert not isolated._corrections(search, 3)
    assert search.info["evaluations"] == 3 and not geom.focus
    ((checkpoint, point),) = isolated._corrections(search, 8)
    assert checkpoint == 1 and search.info["evaluations"] <= 8
    assert point.x[e.keys.index("b")] >= 1.6
    assert point.x[e.keys.index("g")] == model["fit"]["parameters"]["g"]
    assert not geom.focus
