"""Domain constraints between observation knots for guarded training."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import interval_domain as checks
from autoformalism.research.fit_protection import ProtectedSearch
from autoformalism.research.staged_fit_search import Search

pytest.importorskip("casadi")


def _case(initial=0.125):
    contract = {"targets": ["y"], "target_domains": {"y": "nonnegative"}}
    spec = {
        "graph": {
            "variable_types": {"y": "differential"},
            "sources": {"y": ["u"]},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "formula": {
            "equations": {"y": "gain*u"},
            "initializers": {},
            "parameters": {"gain": 2.0},
        },
        "evidence": {},
    }
    row = {
        "trajectory_id": "train_0",
        "time": [0, 1],
        "targets": {"y": [initial, 100]},
        "inputs": {"u": [-1, 1]},
        "auxiliaries": {},
        "covariates": {},
    }
    return contract, spec, {"gain": 1.0}, row


def test_standalone_minimum_between_positive_knots_and_guard_rows():
    c, s, p, r = _case()
    # y(t) = 1/8 - t + t^2 on train_0, positive throughout train_1.
    train = [r, r | {"trajectory_id": "train_1", "targets": {"y": [1, 10]}}]
    before = deepcopy(train)
    report = checks.audit(c, s, p, train, 2)
    assert train == before
    assert report == json.loads(json.dumps(report, allow_nan=False))
    assert report["status"] == "failed"
    (w,) = report["witnesses"]
    assert w["method"] == "affine"
    assert (w["trajectory_id"], w["time"], w["minimum"]) == ("train_0", 0.5, -0.125)
    (cut,) = checks.guard_rows(train, report)
    assert cut.time[0] == 0 and cut.time[-1] == 1 and 0.5 in cut.time
    assert cut.inputs["u"][cut.time.index(0.5)] == 0
    assert set(cut.targets["y"]) == {0.125}
    with pytest.raises(ValueError, match="outside training"):
        checks.guard_rows([train[1]], report)


def test_exact_relaxation_detects_a_dip_missed_by_sixteen_subdivisions():
    # y(t) = exp(.37-t) - 1 + (t-.37) - depth, with a minimum at .37.
    depth = 1e-6
    c, s, p, r = _case(math.expm1(0.37) - 0.37 - depth)
    s["formula"]["equations"]["y"] = "gain * (u-y)"
    s["graph"]["sources"]["y"] = ["u", "y"]
    r["inputs"]["u"] = [-0.37 - depth, 0.63 - depth]
    grid = checks._grid(r["time"])
    assert min(np.expm1(0.37 - grid) + grid - 0.37 - depth) > 0
    report = checks.audit(c, s, p, [r], 2)
    (w,) = report["witnesses"]
    assert w["time"] == pytest.approx(0.37)
    assert w["minimum"] == pytest.approx(-depth)
    (guard,) = checks.guard_rows([r], report)
    assert w["time"] in guard.time
    assert np.allclose(guard.inputs["u"], np.array(guard.time) - 0.37 - depth)


def test_nonlinear_algebraic_readout_and_offset_get_their_own_guards():
    c, s, p, r = _case(1)
    s["graph"]["variable_types"]["z"] = "algebraic"
    s["graph"]["sources"]["z"] = ["u"]
    s["formula"]["equations"]["z"] = "u**2+0.5"
    c["targets"].append("z")
    c["target_domains"]["z"] = "positive"
    r["targets"]["z"] = [1.5, 1.5]
    s["evidence"]["offsets"] = {"z": "background"}
    r["auxiliaries"]["background"] = [1.0, 1.0]
    rep = checks.audit(c, s, p, [r], 4)
    (w,) = rep["witnesses"]
    assert (w["method"], w["target"], w["kind"]) == ("subdivision", "z", "contribution")
    assert w["minimum"] == -0.5 and w["time"] == 0.5
    (guard,) = checks.guard_rows([r], rep)
    assert set(guard.auxiliaries["background"]) == {1.0}
    del s["evidence"]["offsets"]
    s["formula"]["equations"]["z"] = "u**2"
    assert checks.audit(c, s, p, [r], 2)["reasons"] == ["z interval domain"]
    c["target_domains"]["z"] = "nonnegative"
    passed = checks.audit(c, s, p, [r], 2)
    assert not passed["reasons"] and not checks.guard_rows([r], passed)


def test_transfer_depth_and_shared_initialization_do_not_reuse_observations():
    c, s, p, r = _case(1)
    s["graph"]["variable_types"]["z"] = "differential"
    s["graph"]["sources"]["z"] = ["u"]
    s["graph"]["initializers"]["z"] = {"mode": "map", "state_initials": ["y"]}
    s["formula"]["equations"]["z"] = "gain*u"
    s["formula"]["initializers"]["z"] = "state0_y / 8"
    s["evidence"]["transfer"] = ["z", "y"]
    (w,) = checks.audit(c, s, p, [r], 8)["witnesses"]
    assert w["target"] == "z" and w["kind"] == "upstream"
    assert w["minimum"] == pytest.approx(-0.125, abs=1e-9)


def test_closed_autonomous_and_small_decay_and_nonlinear_fallback():
    c, s, p, r = _case(1)
    s["graph"]["sources"]["y"] = ["y"]
    s["formula"]["equations"]["y"] = "-gain*y"
    del r["inputs"]["u"]
    report = checks.audit(c, s, p, [r], 4)
    assert report["minimum"][0]["minimum"] == pytest.approx(math.exp(-1))
    p["gain"] = 1e-9
    assert checks.audit(c, s, p, [r], 2)["minimum"][0]["minimum"] == pytest.approx(
        1 - 1e-9
    )
    s["formula"]["equations"]["y"] = "-gain*y**2"
    p["gain"] = 1.0
    point = checks.audit(c, s, p, [r], 2)["minimum"][0]
    assert point["method"] == "subdivision"
    assert point["minimum"] == pytest.approx(0.5)


def test_nonfinite_or_uncertain_rollout_cannot_pass():
    c, s, p, r = _case()
    s["formula"]["equations"]["y"] = "exp(gain)*u"
    assert checks.audit(c, s, {"gain": 900.0}, [r], 4)["status"] == "unresolved"
    with pytest.raises(ValueError, match="replay parameters"):
        checks.audit(c, s, {}, [r], 2)
    with pytest.raises(ValueError, match="unique train"):
        checks.audit(c, s, p, [r | {"trajectory_id": "val_0"}], 4)
    with pytest.raises(ValueError, match="resolution"):
        checks.audit(c, s, p, [r], 7)
    s["graph"]["initializers"]["y"]["scope"] = "trajectory"
    with pytest.raises(ValueError, match="shared"):
        checks.audit(c, s, p, [r], 4)
    c["target_domains"]["y"] = "unspecified"
    with pytest.raises(ValueError, match="supported"):
        checks.audit(c, s, p, [r], 4)


def test_witness_constrains_refit_without_changing_the_sample_loss():
    # This triangular forcing integrates to zero, so its gain is invisible to
    # the two observations. The interior nonnegativity bound is gain <= 1/2.
    c, s, p, r = _case()
    r["targets"]["y"][1] = 0.25
    engine = Search(c, s, [r], {"unused_inputs": [], "fixed": {}}, 100)
    reference = {
        "fit": {"parameters": p},
        "events": {"train_0": {"y": 4}},
        "nmse": 4,
        "per_target": {"y": 4},
        "points": [],
        "contrasts": {"pairs": []},
    }
    original = ProtectedSearch(engine, reference, [], 100).run(p)
    report = checks.audit(c, s, original["parameters"], engine.rows, 2)
    assert report["reasons"]
    refined = ProtectedSearch(
        engine, reference, [], 100, extra=checks.guard_rows(engine.rows, report)
    ).run(p)
    assert original["terminal_matches"] and refined["terminal_matches"]
    assert original["feature_mse"] == pytest.approx(refined["feature_mse"])
    assert 0 < refined["parameters"]["gain"] <= 0.5
    assert not checks.audit(c, s, refined["parameters"], engine.rows, 4)["reasons"]
