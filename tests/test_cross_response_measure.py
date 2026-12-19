"""Only artificial training events are used here."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.cross_response import measure as a


def panel(profile=None, aux=False):
    change = [0, 1, 2, 1, 0, -1, 0]
    rows = []
    curves = []
    for j in range(2):
        u = [0, j, j, 0, 0, 0, 0]
        target = {
            "red": [6 + j * x for x in change],
            "blue": [9 - j * x for x in change],
        }
        row = {
            "trajectory_id": "train_" + str(j),
            "time": list(range(7)),
            "inputs": {"knob": u},
            "covariates": {},
            "auxiliaries": {"mix": u if aux else [0] * 7},
            "targets": target,
        }
        p = deepcopy(target)
        p["blue"] = [9 + j * x for x in (change if profile is None else profile)]
        rows.append(row)
        curves.append(
            {
                "time": row["time"],
                "trajectory_id": row["trajectory_id"],
                "observed": target,
                "predicted": p,
            }
        )
    c = {
        "targets": ["red", "blue"],
        "external_inputs": ["knob"],
        "required_inputs": ["knob"],
    }
    return c, rows, curves


def describe(*args):
    c, r, y = args
    return a.describe(c, r, {"curves": y}, {"blue": 1.0, "red": 1.0})


def test_heights_timing_ties_zero_and_plateaus():
    t = [1, 2, 3, 6, 7, 9]
    y = [-1, -3, -2.8, 1, -3, 0.1]
    good = a.shape(t, y, [-1, -2.5, -3, 0, -2, 0])
    assert good["timing_ok"] and good["timing_error"] == 1 and good["window"] == [2, 3]
    other = a.shape(t, y, [-1, -2.5, -2.8, 0, -3, 0])
    assert not other["timing_ok"] and other["magnitude_ok"]
    assert a.shape(t, y, [0] * 6)["fitted_reversal"] is None
    with pytest.raises(ValueError):
        a.shape(t, [0] * 6, y)
    with pytest.raises(ValueError):
        a.shape([0] * 6, y, y)


def test_secondary_reversal_and_success_protection():
    ref = describe(*panel())
    (w,) = a.priorities(ref)
    assert w["target"] == "blue"
    assert w["shape"]["actual_time"] == 2
    assert a.related(ref, w)[0]["target"] == "red"
    args = panel([0, -1, -2, -1, 0, 1, 0])
    fixed = describe(*args)
    assert a.lookup(fixed, w)["resolved"]
    assert not a.preserved(ref, fixed, w)
    args[2][1]["predicted"]["red"][2] -= 0.1
    assert "peak_error/red" in a.preserved(ref, describe(*args), w)
    assert not a.priorities(describe(*panel(aux=True)))
    assert a.counts(fixed)["resolved"] == 2


def test_control_bound_is_attained_if_unrestricted_over_a_ball():
    c, r, y = panel()
    for curve in y:
        curve["predicted"]["blue"] = [z + 4 for z in curve["predicted"]["blue"]]
    ref = describe(c, r, y)
    w = a.priorities(ref)[0]
    curves = {h["trajectory_id"]: h for h in y}
    bound = a.fixed_control_bound(w, ref, curves)
    t, signal, _ = a.changes(w, curves)
    allowed = 0.5 * np.linalg.norm(signal)
    opt = np.full(len(t), 4.0) - allowed / np.sqrt(len(t))
    assert np.mean(opt**2) == pytest.approx(bound["nmse_floor"])
    with pytest.raises(ValueError):
        a.changes(w | {"start": 0}, curves)


def test_provenance_and_replay_layout_rejected():
    c, rows, curves = panel()
    rows[0]["trajectory_id"] = "test_0"
    with pytest.raises(ValueError):
        describe(c, rows, curves)
    c, rows, curves = panel()
    curves[0]["observed"] = deepcopy(curves[0]["observed"])
    curves[0]["observed"]["blue"][1] += 2
    with pytest.raises(ValueError):
        describe(c, rows, curves)
