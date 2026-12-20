"""Affine graph compression keeps feedback and rejects nonlinear switching."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.shape_response import affine
from tests.test_cross_response_projection import controls

pytest.importorskip("casadi")


def fixture():
    base, rows = controls()
    layout = {
        "inputs": ["drive"],
        "initial": ["angle", "position"],
        "covariates": [],
        "auxiliaries": [],
    }
    return {
        "spec": base["spec"],
        "parameters": base["fit"]["parameters"],
        "layout": layout,
    }, [inputs(r) for r in rows]


def test_linear_replay_preserves_forcing_and_measured_start():
    model, events = fixture()
    matrix = affine.compile_graph(model)
    direct = affine.batch(matrix, events)[1]
    t = np.asarray(events[1]["time"])
    assert direct["angle"] == pytest.approx(10.0 + t**2 / 2)
    assert direct["position"] == pytest.approx(1.0 + t**2)
    muted = affine.batch(matrix, events, neutral={"driver": "drive", "zero": 0.0})
    assert muted[0] == muted[1]
    with pytest.raises(ValueError):
        affine.batch(matrix, [events[0] | {"targets": {}}])
    with pytest.raises(ValueError):
        affine.batch(matrix, events, neutral={"driver": "drive", "zero": 1.0})


def test_couplings_are_retained_and_new_terms_only_force_their_target():
    model, _ = fixture()
    g = model["spec"]["graph"]
    g["sources"]["position"] = ["drive", "angle", "position"]
    model["spec"]["formula"]["equations"]["position"] = "h*drive+3*angle-position"
    m = affine.compile_graph(model)
    a, b, e = affine.transfer(m)
    assert np.allclose(b, [[0.0, 0.0], [3.0, 0.0]])
    assert np.allclose(e, np.eye(2))
    assert a[1, 1] == -1
    m["signals"].append("ghost")
    changed = deepcopy(model)
    changed["spec"]["formula"]["equations"]["angle"] = "k*max(0,drive)"
    with pytest.raises(ValueError, match="Non-affine"):
        affine.compile_graph(changed)


def test_reject_unstable_or_parameter_mismatch():
    m, _ = fixture()
    m["spec"]["graph"]["sources"]["position"] = ["position", "drive"]
    m["spec"]["formula"]["equations"]["position"] = "h*drive+position"
    with pytest.raises(ValueError, match="Growing"):
        affine.compile_graph(m)
    with pytest.raises(ValueError, match="coefficients"):
        affine.compile_graph(m | {"parameters": {}})


def test_isolated_forcing_is_allowed_only_as_an_additive_driver_response():
    model, events = fixture()
    g = model["spec"]["graph"]
    f = model["spec"]["formula"]
    g["variable_types"]["store"] = "differential"
    g["initializers"]["store"] = {"mode": "value", "scope": "shared_training"}
    g["sources"]["store"] = ["drive", "store"]
    f["equations"]["store"] = "drive-store"
    f["initializers"]["store"] = "0"
    g["sources"]["angle"] = ["drive", "store"]
    f["equations"]["angle"] = "k*drive+store**2"
    d = {"driver": "drive", "zero": 0.0}
    m = affine.compile_graph(model, pulse=d)
    assert m["isolated"] == ["store"]
    off = affine.batch(m, events, neutral=d)
    assert off[0] == off[1]
    with pytest.raises(ValueError, match="neutral"):
        affine.batch(m, events)
    with pytest.raises(ValueError, match="affine"):
        affine.compile_graph(model)
    g["sources"]["angle"].append("angle")
    f["equations"]["angle"] = "k*drive+store**2*angle"
    with pytest.raises(ValueError, match="affine"):
        affine.compile_graph(model, pulse=d)
    f["equations"]["angle"] = "k*drive+store**2"
    g["sources"]["angle"].remove("angle")
    f["initializers"]["store"] = "1"
    with pytest.raises(ValueError, match="affine"):
        affine.compile_graph(model, pulse=d)
