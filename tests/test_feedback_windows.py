"""Verify secondary-response localization without domain-specific target names."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import (
    discovery_checks,
    feedback_windows,
    fit_contrasts,
    response_shape,
)


def _case(*, unit=1, secondary=True, required=True, tiny=None):
    """Two controls with a shared early peak plus one matched input change."""
    t = [0, 1, 2, 4, 7, 8, 11, 14]
    scales = {"x": 1.0}
    if secondary:
        scales["z"] = float(abs(unit))
        if tiny is None:
            scales["w"] = 1.0
    contract = {
        "external_inputs": ["d"],
        "required_inputs": ["d"] if required else [],
        "targets": list(scales),
    }
    train, curves = [], []
    for i in range(3):
        on = int(i == 2)
        effect = on * np.array([0, 0, 12, 5, 1, -1, -1, 0])
        y = {"x": np.add(effect, [0, 1, 4, 6, 3, 1, 0, 0]).tolist()}
        p = {"x": np.add(effect, [0, 4, 6, 2, 2, 0, 0, 0]).tolist()}
        if secondary:
            z = unit * on * np.array([0, 0, 0, 1, 2, 3, 1, 0])
            if tiny is None:
                zerr = unit * on * np.array([0, -2, -4, -3, 2, 0, 0, 0])
                y["w"] = (on * np.array([0, 1, 2, 1, 0, 0, 0, 0])).tolist()
                p["w"] = (2 * np.array(y["w"])).tolist()
            else:
                z = z * 1e-8
                zerr = on * np.asarray(tiny)
            y["z"] = z.tolist()
            p["z"] = (z + zerr).tolist()
        panel = {"trajectory_id": f"train_{i}", "time": t}
        train.append(
            panel
            | {
                "inputs": {"d": [0, on] + [0] * 6},
                "auxiliaries": {},
                "covariates": {},
                "targets": y,
            }
        )
        curves.append(panel | {"observed": deepcopy(y), "predicted": p})
    report = {
        "contrasts": fit_contrasts.assess(contract, train, curves, scales),
        "events": {
            r["trajectory_id"]: discovery_checks.error([r], scales)[1] for r in curves
        },
        "fit": {"scales": scales.copy()},
    }
    report["response_shape"] = response_shape.assess(report, curves)
    return report, curves, scales, train


@pytest.mark.parametrize("unit", [1, -200, 0.125])
def test_secondary_interval_independent_of_units_with_other_channel_flags(unit):
    report, curves, scales, train = _case(unit=unit)
    before = deepcopy((report, curves, scales, train))
    r = feedback_windows.assess(report, curves, scales, train=train)
    assert before == (report, curves, scales, train)
    assert r == json.loads(json.dumps(r, allow_nan=False))
    assert feedback_windows.assess(report, curves[::-1], scales, train=train[::-1]) == r
    assert r["training_only"] and not r["causal_attribution"]
    assert r["status"] == "selected" and len(r["pairs"]) == 2
    s = r["selection"]
    assert (s["driver"], s["primary"], s["target"]) == ("d", "x", "z")
    assert (s["on"], s["off"], s["start"]) == ("train_2", "train_0", 1)
    assert (s["lo"], s["hi"], s["index"], s["time"]) == (1, 4, 2, 2)
    assert s["score"] == 4 and s["error"] == -4 * unit
    assert s["rmse"] == pytest.approx(np.sqrt(29 / 3) * abs(unit))
    for pair in r["pairs"]:
        x, z, w = (pair["channels"][k] for k in ("x", "z", "w"))
        assert x["level_rmse"] > 0 and x["change_rmse"] == 0
        assert x["common_share"] == pytest.approx(1)
        assert "focal_peak_error" in z["flags"] and "own_peak_error" not in z["flags"]
        assert z["phases"]["peak"] == {"lo": 5, "hi": 6, "rmse": 0, "signed_mean": 0}
        assert {"local_error", "own_peak_error", "amplitude_error"} <= set(w["flags"])
        assert w["predicted_at_observed_peak"] - w["observed_peak"] == 2
        assert pair["unexposed_timing"]["repeated"] == [
            {
                "kind": "peak",
                "direction": "early",
                "events": ["train_0", "train_1"],
                "lag_range": [-2, -2],
            }
        ]


@pytest.mark.parametrize(
    ("errors", "selected"),
    [
        ([0, 0, 1e-6, 1e-6, 0, 0, 0, 0], False),
        ([0, 0, 2, -2, 0, 0, 0, 0], False),
        ([0, 0, 2, 2, 0, 0, 0, 0], True),
    ],
)
def test_weak_signals_require_sustained_absolute_error(errors, selected):
    report, curves, scales, train = _case(tiny=errors)
    r = feedback_windows.assess(report, curves, scales, train=train)
    z = r["pairs"][0]["channels"]["z"]
    assert "weak_signal" in z["flags"]
    assert "own_peak_error" not in z["flags"]
    assert z["relative_change_rmse"] is None and not z["phases"]
    assert (r["selection"] is not None) == selected
    assert ("isolated_sample" in z["flags"]) == (errors[3] < 0)


@pytest.mark.parametrize(
    ("args", "status"),
    [
        ({"required": False}, "no_pair"),
        ({"secondary": False}, "no_secondary"),
        ({"tiny": [0] * 8}, "no_mismatch"),
    ],
)
def test_abstention(args, status):
    report, curves, scales, train = _case(**args)
    r = feedback_windows.assess(report, curves, scales, train=train)
    assert r["status"] == status and r["selection"] is None


@pytest.mark.parametrize(
    "fault",
    [
        "split",
        "duplicate",
        "scale",
        "observations",
        "schedule",
        "forecast",
        "missing_pair",
    ],
)
def test_stale_or_nontraining_data_rejected(fault):
    report, curves, scales, train = _case()
    if fault == "split":
        train[0]["trajectory_id"] = "test_0"
    elif fault == "duplicate":
        curves.append(curves[0])
    elif fault == "scale":
        scales["z"] = 2.0
    elif fault == "observations":
        curves[0]["observed"]["w"][2] += 1
    elif fault == "forecast":
        curves[2]["predicted"]["x"][2] += 1
    elif fault == "missing_pair":
        report["response_shape"]["pairs"].pop()
    else:
        train[2]["inputs"]["d"][1] = 2
    with pytest.raises(ValueError):
        feedback_windows.assess(report, curves, scales, train=train)
