"""Training-only edit proposals and matched refits of ordinary model locks."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts import matched_level_refit as study
from tests.test_feedback_probes import packet as packet

__all__ = ["packet"]


@pytest.fixture
def ordinary():
    """Opposite interventions need the same missing, even response."""
    spec = {
        "graph": {
            "variable_types": {"y": "differential"},
            "sources": {"y": ["u"]},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": {
            "equations": {"y": "a*u"},
            "parameters": {"a": 1.0},
            "initializers": {},
        },
        "evidence": {"assignments": []},
    }
    contract = {
        "targets": ["y"],
        "mode": "coupled",
        "external_inputs": ["u"],
        "required_inputs": [],
        "auxiliaries": [],
        "requirements": [],
        "required_paths": [],
        "target_domains": {"y": "nonnegative"},
        "initialization_mode": "common_hidden_preparation",
        "descriptions": {"u": "signal"},
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0.0, 1.0, 2.0, 3.0],
            "inputs": {"u": [v] * 4},
            "targets": {"y": [10 + (v + 0.06 * np.tanh(v) ** 2) * t for t in range(4)]},
            "auxiliaries": {},
            "covariates": {},
        }
        for i, v in enumerate((-1, 1))
    ]
    p = {
        "status": "ready",
        "numerical_agreement": True,
        "seed": 9,
        "fit": {"rk4_substeps": 2},
        "contract": contract,
        "spec": spec,
        "train": rows,
        "omitted": ["train_2"],
    }
    engine = study.reader.refit_feedback.engine_for(p)
    fit, pred = engine.replay({"parameters": {"a": 1.0}})
    return p | {"fit": fit, "curves": pred["curves"]}


def test_curvature_wins_only_after_comparing_two_confirmed_controls(ordinary):
    frozen = deepcopy(ordinary)
    seen = []
    result = study.run(ordinary, 100, lambda c, n: seen.append((c, n)))
    assert frozen == ordinary
    assert result["status"] == "challenger_supported"
    assert result["control"] is None and seen == [(None, result["control_calls"])]
    detail = result["details"]
    assert detail["nomination"]["edit"] == "curvature:y:u"
    assert detail["revision_gate"]["gain_over_control"] > detail["threshold"]
    assert detail["revision_gate"]["gain_over_incumbent"] > detail["threshold"]
    for arm in ("control", "revision"):
        rows = detail[arm]
        assert [r["start"] for r in rows] == [0, 1]
        assert all(r["budget"] == 100 and r["terminal_matches"] for r in rows)
        assert sum(r["calls"] for r in rows) == result[arm + "_calls"]
    assert result["screen_calls"] >= 5 + detail["nomination"]["screened"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_adequate_unmodified_refit_and_multiple_targets(packet):
    packet["contract"]["required_inputs"] = []
    result = study.run(packet, 100)
    assert result["control"]["fit"]["parameters"]["k"] == pytest.approx(0.3, abs=1e-5)
    assert result["status"] == "control_supported"
    assert result["revision"] is None
    assert "insufficient_objective_gain" in result["details"]["reasons"]


def test_moving_extrema_guards_use_predicted_locations_and_tangents(ordinary):
    search = study._Levels(study._packet(ordinary), 80)
    # Observed extrema at the endpoints. The perturbed forecast instead
    # reaches its minimum and maximum at interior knots.
    d = np.zeros((*search.reference.shape[:2], 2))
    obs = search.e.obs[0, :4]
    d[0, :4, 0] = ([10, 6, 11, 8] - obs) / search.e.scale[0]
    d[0, :4, 1] = [0, 2.5, 3.5, 0]
    keys = list(search.ceilings)
    guard = np.stack(search.additional_guards(d))
    h = 1e-6
    plus, minus = [
        np.stack(search.additional_guards(d[..., :1] + sign * h * d[..., 1:]))
        for sign in (1, -1)
    ]
    for key in ("height/peak/train_0/y", "height/dip/train_0/y"):
        j = keys.index(key)
        assert guard[j, 1] != 0
        assert guard[j, 1] == pytest.approx((plus[j, 0] - minus[j, 0]) / (2 * h))
    curves = deepcopy(ordinary["curves"])
    curves[0]["predicted"]["y"] = [10, 6, 11, 8]
    changed = search.losses(curves)
    assert changed["timing/peak/train_0/y"] > search.locked["timing/peak/train_0/y"]
    assert study._allowance("timing/peak/train_0/y") == 0


def test_budget_failure_does_not_screen_alternatives(ordinary, monkeypatch):
    monkeypatch.setattr(
        study, "_screen", lambda *_: pytest.fail("screen after failure")
    )
    seen = []
    r = study.run(ordinary, 2, lambda c, n: seen.append((c, n)))
    assert r["status"] == "keep_incumbent"
    assert r["control_calls"] == 4 and seen == [(None, 4)]
    assert not r["revision_calls"] and not r["screen_calls"]


@pytest.mark.parametrize(
    "damage",
    [
        lambda p: p.update(numerical_agreement=False),
        lambda p: p.update(omitted=["train_1"]),
        lambda p: p["fit"].update(formula_sha256="different"),
        lambda p: p["contract"].update(balance={"source": {}}),
        lambda p: p["train"][0].update(trajectory_id="test_0"),
    ],
)
def test_do_not_optimize_ineligible_or_mismatched_parents(ordinary, damage):
    damage(ordinary)
    r = study.run(ordinary, 100)
    assert r["status"] == "keep_incumbent"
    assert r["details"]["reasons"]
    assert r["control_calls"] == r["revision_calls"] == r["screen_calls"] == 0
