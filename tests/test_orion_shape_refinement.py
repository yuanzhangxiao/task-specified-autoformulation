"""Synthetic private-coefficient continuation checks. No benchmark inputs."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts import orion_isolated_response as isolated
from scripts import orion_shape_refinement as shape
from scripts.cross_response import audit, isolation, measure, structure
from tests.test_orion_crossfit import _fixture, _geometry
from tests.test_orion_isolated_response import _ramp


def _seed(model, **params):
    return structure.bind(
        model, model["spec"], model["fit"]["parameters"] | params, "checkpoint"
    )


@pytest.mark.parametrize("slot", range(2))
@pytest.mark.parametrize("gain, qualified", [(1.2, False), (1.61, True)])
def test_refine_checkpoint_with_no_reversal_using_original_witness(
    slot, gain, qualified
):
    model, rows = _fixture(second=True)
    seed = _seed(model, b=gain)
    before = deepcopy((model, seed, rows))
    assert not measure.priorities(audit.baseline(seed, rows)[0])
    result = shape.solve(model, rows, start=seed, slot=slot, max_evaluations=12)
    assert (model, seed, rows) == before
    assert result["status"] == "fitted" and result["fits"] == 1
    assert 0 < result["evaluations"] <= 12
    info = result["diagnostics"]
    assert info["start_eligible"] is qualified and info["eligible"]
    assert info["witness"][-1] == "y" and info["private"] == ["a", "b"]
    assert info["protected_samples"] == {"q": 12}
    check = info["checks"][info["selected_check"]]
    assert check["exact"] and check["fine_loss"] < info["initial_fine_loss"]
    child = result["model"]
    assert child["fit"]["parameters"]["b"] == pytest.approx(2.0, abs=0.001)
    assert isolation.unchanged_except(model, child, info["private"])
    assert isolated._fixed_predictions(model, rows, "y") == isolated._fixed_predictions(
        child, rows, "y"
    )
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("slot", range(2))
def test_cold_replay_is_deterministic_across_renaming_and_units(slot):
    m, rows = _ramp(0.05, "drift", 60.0)
    a = shape.solve(m, rows, slot=slot, max_evaluations=16)
    assert a["status"] == "fitted" and a["diagnostics"]["eligible"]
    assert a["diagnostics"]["target"] == "drift"
    assert a == shape.solve(m, rows, start=m, slot=slot, max_evaluations=16)
    assert shape.solve(a["model"], rows)["reason"] == "no clean reversal"


def test_landmark_residuals_interpolate_crossings_and_have_exact_tangent():
    model, rows = _fixture(second=True)
    _, geom, _ = _geometry(model, rows)
    y = np.array([0.0, -2.0, -1.5, -0.5, 0.5, 1.0])
    p = replace(
        geom.focus_output,
        time=np.array([0.0, 0.5, 1, 3, 6, 10]),
        observed=y,
        peak=1,
    )
    f = np.array([0.0, -1.0, -1.2, -0.4, 0.8, 0.9])
    d = np.array([0.0, 0.5, 1, 2, 4, 8])
    errors = shape._features(p, np.column_stack((f, d)))
    assert errors[1, 0] == pytest.approx(0.15)
    assert errors[2, 0] == pytest.approx(-0.1)
    assert errors[3, 0] == pytest.approx(0.05)
    np.testing.assert_allclose(
        shape._features(p, (f + d)[:, None])[:, 0], errors.sum(axis=1)
    )
    np.testing.assert_allclose(
        shape._features(replace(p, observed=-y * 5), -5 * np.column_stack((f, d))),
        errors,
    )


def test_opposite_excursion_must_follow_the_dominant_response():
    signal = np.array([-0.8, 0.2, 1.0, 0.5, 0.0, -0.1, -0.3, 0.0])
    assert shape._landmarks(signal) == (3, 5, 6)
    assert shape._landmarks(signal[:5]) == (3, None, None)
    assert shape._landmarks(signal[:3]) == (None, None, None)


def test_checkpoint_cannot_change_a_protected_bit_or_relax_original_limits(monkeypatch):
    m, rows = _fixture(second=True)
    checkpoint = _seed(m, b=1.8)
    original = isolated._fixed_predictions

    def corrupt(candidate, train, target):
        exact = original(candidate, train, target)
        if candidate == checkpoint:
            v = exact["q"][0]
            exact["q"][0] = bytes([v[0] ^ 1]) + v[1:]
        return exact

    monkeypatch.setattr(isolated, "_fixed_predictions", corrupt)
    with pytest.raises(ValueError, match="protected sample"):
        shape.solve(m, rows, start=checkpoint)


def test_seed_identity_is_part_of_the_receipt_but_cannot_change_nomination():
    m, rows = _fixture(second=True)
    receipts = [
        shape.solve(m, rows, start=_seed(m, b=b), max_evaluations=1)
        for b in (1.62, 1.9)
    ]
    a, b = [r["diagnostics"] for r in receipts]
    assert a["pin"] != b["pin"] and a["witness"] == b["witness"]
    assert a["initial_nmse"] == b["initial_nmse"]
    assert a["initial_fine_loss"] > b["initial_fine_loss"]
    assert all(r["model"] is None and r["evaluations"] == 1 for r in receipts)


def test_same_graph_is_required_even_for_a_numerically_identical_start():
    model, rows = _fixture(second=True)
    spec = deepcopy(model["spec"])
    spec["formula"]["equations"]["q"] += "+0"
    changed = structure.bind(model, spec, model["fit"]["parameters"], "changed")
    with pytest.raises(ValueError, match="graph"):
        shape.solve(model, rows, start=changed)
    with pytest.raises(ValueError, match="frozen"):
        shape.solve(model, rows, start=_seed(model, g=1.001))
    with pytest.raises(ValueError, match="Unbound"):
        shape.solve(model, rows, start=model | {"pin": "stale"})
    with pytest.raises(ValueError, match="protections"):
        shape.solve(model, rows, start=_seed(model, a=20.0))


def test_zero_structural_freedom_abstains_and_no_budget_or_split_bypass():
    m, rows = _fixture(second=True)
    for slot in (True, 2, -1):
        with pytest.raises(ValueError, match="slot"):
            shape.solve(m, rows, slot=slot)
    for budget in (False, 0, 61):
        with pytest.raises(ValueError, match="budget"):
            shape.solve(m, rows, max_evaluations=budget)
    with pytest.raises(ValueError, match="train"):
        shape.solve(m, [rows[0] | {"trajectory_id": "val_0"}, *rows[1:]])
    limited = shape.solve(m, rows, max_evaluations=1)
    assert limited["evaluations"] == 1 and limited["model"] is None
    s = deepcopy(m["spec"])
    s["graph"]["sources"]["q"].append("y")
    s["formula"]["equations"]["q"] += "+coupling*y"
    s["formula"]["parameters"]["coupling"] = 0.0
    coupled = structure.bind(
        m, s, m["fit"]["parameters"] | {"coupling": 0.0}, "coupled"
    )
    result = shape.solve(coupled, rows)
    assert result["reason"] == "no isolated coordinates"
    assert result["evaluations"] == 0 and result["model"] is None
