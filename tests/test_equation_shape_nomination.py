"""Paired event evidence distinguishes a true shape edit, a linear null and aliases."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts import equation_shape_nomination as screen
from scripts import t2_shape_nomination as adapter
from tests.test_t2_conditional_insulin_fit import routed


def toy(curvature: float):
    ids = [f"e{i}" for i in range(6)]
    x = np.linspace(0, 3, 51)[None, :] * np.linspace(0.7, 2.1, len(ids))[:, None]
    q = np.flip(x, axis=1)
    # The frozen equation uses 2*x + 2*q. The generating change affects x only.
    y = 2 * x / (1 + curvature * x) + 2 * q
    grid = np.array([0, 0.5, 1, 2])
    gains = np.array([0, 0.5, 1, 2, 4, 8])
    profiles = {}
    for label, driver, other in (("x", x, q), ("q", q, x)):
        losses = np.array(
            [
                [
                    np.mean(
                        (2 * other + a * driver / (1 + b * driver) - y) ** 2, axis=1
                    )
                    for a in gains
                ]
                for b in grid
            ]
        )
        profiles[label] = screen.TermProfile(grid, gains, losses, 2)
    return ids, profiles


def test_true_shape_is_nominated_and_driver_is_identified():
    ids, profiles = toy(0.5)
    result = screen.nominate(ids, profiles)
    assert result["decision"] == "x" and result["tied_best_edits"] == ["x"]
    assert result["terms"]["x"]["events_with_lower_mse"] == len(ids)
    for record in result["terms"]["x"]["events"].values():
        assert record["candidate_curvature"] == 0.5
        assert record["candidate_mse"] < 1e-20


def test_null_repeated_drivers_and_noncomparable_parents():
    ids, profiles = toy(0)
    assert screen.nominate(ids, profiles)["decision"] == "retain_linear"
    ids, profiles = toy(0.5)
    same = {"z1": profiles["x"], "z2": profiles["x"]}
    out = screen.nominate(ids, same)
    assert out["decision"] == "z1"
    assert out["tied_best_edits"] == ["z1", "z2"]
    bad = deepcopy(profiles["q"])
    bad.losses[:] += 16
    with pytest.raises(ValueError, match="same incumbent"):
        screen.nominate(ids, profiles | {"q": bad})


def test_one_exceptional_event_cannot_force_a_revision():
    ids, profiles = toy(0.5)
    p = profiles["x"]
    # All except one event are completely insensitive to curvature.
    p.losses[:, :, 1:] = p.losses[:1, :, 1:]
    out = screen.nominate(ids, {"x": p})
    assert out["terms"]["x"]["informative_events"] == 1
    assert out["decision"] == "retain_linear"


def test_scored_event_cannot_choose_its_own_gain_or_shape():
    ids, profiles = toy(0.5)
    p = profiles["x"]
    own = screen.nominate(ids, {"x": p})["terms"]["x"]["events"][ids[0]]
    p.losses[:, :, 0] = np.arange(len(p.shapes) * len(p.gains)).reshape(
        len(p.shapes), len(p.gains)
    )
    edited = screen.nominate(ids, {"x": p})["terms"]["x"]["events"][ids[0]]
    for key in ("linear_gain", "candidate_curvature", "candidate_gain"):
        assert own[key] == edited[key]
    assert own["candidate_mse"] != edited["candidate_mse"]


def test_adapter_rejects_events_outside_registered_fitting_rows():
    row, ep = routed()
    parent = ep | {"fit_source": "simulated"}
    row2 = row | {"trajectory_id": "train_second"}
    with pytest.raises(ValueError, match="fitting events"):
        adapter.nominate(parent, [row, row2])
    ids = [row["trajectory_id"], row2["trajectory_id"]]
    parent = parent | {
        "fit_ids": ids,
        "reference": parent["reference"] | {"fit_ids": ids},
    }
    result = adapter.nominate(parent, [row2, row])
    assert json.loads(json.dumps(result)) == result
    assert result["fitting_ids"] == sorted(ids)
    assert set(result["terms"]) == set(adapter.PARAMETERS)
