"""Deterministic matched-event diagnostics use only supplied training rows."""

import json
from copy import deepcopy

import pytest

from autoformalism.research.fit_contrasts import assess, regressions
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.staged_fit_search import Search
from tests.test_staged_fitting import _example


def _case():
    contract = {
        "targets": ["a", "b"],
        "external_inputs": ["u", "meal"],
        "required_inputs": ["u", "meal"],
    }
    train = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1, 2, 3],
            "inputs": {"meal": [0, m, m, 0], "u": [1, 1, 1 + u, 1]},
            "targets": {
                "a": [1, m, m + u, m + 2 * u],
                "b": [10, m, 10 - 4 * u, 10 - u],
            },
            "auxiliaries": {"sensor": [0, 0, 0, u]},
            "covariates": {},
        }
        for i, (m, u) in enumerate([(1, 0), (1, 1), (3, 0)])
    ]
    curves = [
        {
            "trajectory_id": r["trajectory_id"],
            "time": list(r["time"]),
            "observed": deepcopy(r["targets"]),
            "predicted": deepcopy(r["targets"]),
        }
        for r in train
    ]
    return contract, train, curves, {"a": 1, "b": 10}


def test_search_replay_identifies_rare_driver_and_recognizes_recovery():
    contract, spec, train = _example()
    contract["required_inputs"] = ["u"]
    engine = Search(contract, spec, train, analyze_support(contract, spec, train), 7)

    def replay(b):
        fit, result = engine.replay({"parameters": {"a": 1.0, "b": b, "c": 0.4}})
        return assess(contract, train, result["curves"], fit["scales"])

    failed, recovered = replay(-1.0), replay(2.0)
    assert failed["strongest_rare_mismatch"]["direction"] == "wrong_sign"
    assert recovered["inputs"]["u"]["status"] == "adequate"
    assert not recovered["failures"]
    assert not regressions(failed, recovered)
    assert len(regressions(recovered, failed)) == 2


@pytest.mark.parametrize(("peak", "direction"), [(1, "zero"), (0, "wrong_sign")])
def test_required_rare_driver_selected_by_standardized_signal(peak, direction):
    contract, train, curves, scales = _case()
    curves[1]["predicted"]["a"][-1] = peak
    report = assess(contract, train, curves, scales)
    assert report["inputs"]["u"]["support"] == "single_event"
    assert report["inputs"]["u"]["comparison_target"] == "a"
    assert report["failures"] == ["u"]
    assert not report["unresolved"]
    p = report["strongest_rare_mismatch"]
    assert (p["driver"], p["target"], p["start"], p["peak_time"]) == ("u", "a", 2, 3)
    assert p["direction"] == direction and not p["sign_ok"]
    assert p["observed"] == 2 and p["predicted"] == peak - 1
    assert p["changed_auxiliaries"] == ["sensor"]
    assert report["causal_attribution"] is False
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    contract["required_inputs"] = ["meal"]
    optional = assess(contract, train, curves, scales)
    assert not optional["failures"] and optional["strongest_rare_mismatch"] is None


def test_nonmandatory_sign_and_adequacy_are_protected_independently():
    contract, train, curves, scales = _case()
    curves[1]["predicted"]["b"][2] = 9  # right sign, poor magnitude
    parent = assess(contract, train, curves, scales)
    assert not parent["failures"]
    # Reordering events does not change labels, pair selection or scope.
    rev = assess(contract, train[::-1], curves[::-1], scales)
    assert rev == parent
    curves[1]["predicted"]["b"][2] = 11  # wrong sign on secondary target
    curves[2]["predicted"]["a"][1] = 2  # still positive on two active schedules
    trial = assess(contract, train, curves, scales)
    assert not trial["failures"]
    lost = regressions(parent, trial)
    assert [
        (p["driver"], p["target"], p["lost_sign"], p["lost_adequacy"]) for p in lost
    ] == [("meal", "a", False, True), ("u", "b", True, False)]
    assert not regressions(trial, parent)
    with pytest.raises(ValueError, match="scopes"):
        regressions(parent, assess(contract, train, curves, scales | {"a": 2}))
    with pytest.raises(ValueError, match="pairs"):
        regressions(parent, trial | {"pairs": trial["pairs"][::-1]})


@pytest.mark.parametrize(
    "status", ["unexcited", "constant", "no_match", "insufficient_signal"]
)
def test_distinguish_no_evidence_from_fitted_mismatch(status):
    contract, train, curves, scales = _case()
    if status in ("constant", "unexcited"):
        for r in train:
            r["inputs"]["u"] = [int(status == "constant")] * 4
    elif status == "no_match":
        train[1]["auxiliaries"]["sensor"][0] = 3
    else:
        train[1]["targets"] = curves[1]["observed"] = train[0]["targets"]
    report = assess(contract, train, curves, scales)
    assert report["inputs"]["u"]["status"] == status
    assert report["unresolved"] == ["u"]
    assert report["strongest_rare_mismatch"] is None
    assert ("u" in report["failures"]) == (
        status in ("no_match", "insufficient_signal")
    )
    assert not any(p["sign_ok"] for p in report["pairs"] if p["driver"] == "u")


@pytest.mark.parametrize(
    "bad", ["foreign_id", "duplicate", "time", "observation", "nan", "scale", "split"]
)
def test_fail_closed_on_inconsistent_replay(bad):
    contract, train, curves, scales = _case()
    if bad == "foreign_id":
        curves[1]["trajectory_id"] = "train_99"
    elif bad == "duplicate":
        curves.append(curves[0])
    elif bad == "time":
        curves[1]["time"][2] = 1.5
    elif bad == "observation":
        curves[1]["observed"]["b"][1] = 0
    elif bad == "nan":
        curves[1]["predicted"]["b"][1] = float("nan")
    elif bad == "scale":
        scales["a"] = 0
    else:
        curves[1]["trajectory_id"] = train[1]["trajectory_id"] = "other_1"
    with pytest.raises(ValueError):
        assess(contract, train, curves, scales)
