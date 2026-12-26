"""Round trip both parameterizations through full deterministic fitting."""

from dataclasses import asdict

import numpy as np
import pytest

from scripts.feedback_paths.integrate import Data
from scripts.process_evidence import balance, optimize
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_coordinates import varying


def test_real_flow_warm_fit_and_audit_replay():
    raw, m = oscillator()
    b = brief()
    d = Data.prepare(b, raw)
    opt = {"model": asdict(m), "start": 0}
    x = optimize.attempt(b, d, opt, [], budget=32)
    assert x == optimize.attempt(b, d, opt, [], budget=32)
    assert x["result"]["loss"] < 1.0e-5
    assert 10 < x["diagnostic"]["calls"] <= 32
    p = np.array(x["result"]["theta"])
    a = optimize.trajectory(b, d, opt, p)
    assert optimize.score(d, a, []) == (x["result"]["loss"], 0.0)
    y = optimize.attempt(b, d, opt | {"initial": p.tolist()}, [], budget=5)
    assert "window" not in y["diagnostic"]["work"]
    assert y["result"]["loss"] <= x["result"]["loss"] + 1.0e-10
    for n in (0, 109, True):
        with pytest.raises(ValueError):
            optimize.attempt(b, d, opt, [], budget=n)


def test_real_integral_observation_fit_and_shape_check():
    b, _, d = varying()
    (score, spec, pts), *_ = balance.shortlist(b, d, "u1", "y1")[0]
    opt = {"readout": asdict(spec), "initial": pts[0], "start": 0}
    x = optimize.attempt(b, d, opt, [], budget=11)
    assert x["diagnostic"]["calls"] <= 11
    assert np.isfinite(score) and not x["result"]["issues"]
    assert len(x["result"]["edges"]) == 3
    with pytest.raises(ValueError):
        optimize.attempt(b, d, opt | {"model": {}}, [])
