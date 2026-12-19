"""Numerical controls on joint rollout, reset and continuous sensitivities."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import (
    basis,
    construct,
    language,
)
from scripts.graph_release import (
    flow_search as fs,
)
from scripts.graph_release import (
    flow_solve as solver,
)
from scripts.graph_release.flow_terms import geometry
from tests.test_graph_release_construct import PROMPT
from tests.test_graph_release_flow_search import simulated


def setup():
    r = simulated()
    c = language.interpret(PROMPT + " u must affect y. v must affect y.", r)
    info = geometry(c, r, basis.settings(r, c))
    m = fs.proposals(r, c, info, construct.compile_evidence(c, r), "left")["models"][0]
    data, records = solver.prepare(c, info, r)
    return m | {"settings": info, "contract": c}, data, records, r


def test_exact_physics_using_initial_inputs_only():
    m, data, stats, r = setup()
    fit = solver.optimize(m, data, stats, 4, 50)
    review = solver.verify(fit, data, stats)
    assert review["accepted"] and review["mean"] < 1.0e-9
    assert "d(y)/ds" in solver.display(fit)[0]
    result = solver.predict(fit, [inputs(x) for x in r])
    for pred, row in zip(result, r, strict=True):
        np.testing.assert_allclose(pred["y"], row["targets"]["y"], atol=2.0e-5)
    with pytest.raises(ValueError, match="initial"):
        solver.predict(fit, r)


def test_analytic_sensitivities_across_all_terms_and_resets():
    m, data, _, r = setup()
    m["equations"][0]["terms"] = [
        {
            "atom": ["saturation", ["u"], "after", False],
            "gain": 2.0,
            "seed": [4.0, 3.0],
        },
        {"atom": ["hill", ["v"], "lag", True], "gain": 1.0, "seed": [7.0, 1.0]},
        {"atom": ["linear", ["y"], "identity", False], "gain": -3.0, "seed": []},
        {"atom": ["product", ["u", "v"], "serial", False], "gain": 1.2, "seed": [2.0]},
    ]
    m["rule"] = "linear"
    a, *_ = solver.parameters(m["equations"], m["settings"])
    kernel = solver.Engine(m, data, 3, gradient=True)
    direct = solver.Engine(m, data, 3, gradient=False)
    f, df = kernel.run(a)
    assert "af_y_0_0" in solver.display(m)[0]
    np.testing.assert_allclose(f, direct.run(a)[0])
    assert f.shape == (1, 64)
    for j, delta in enumerate(1e-5 * np.eye(len(a))):
        expected = (direct.run(a + delta)[0] - direct.run(a - delta)[0]) / 2.0e-5
        np.testing.assert_allclose(df[:, :, j], expected, atol=1.0e-8)
    events = [inputs(e) for e in r]
    single = solver.predict(m, [events[-1]])[0]
    simultaneous = solver.predict(m, events)
    assert single == simultaneous[-1]
    invalid = deepcopy(m)
    invalid["contract"]["domains"] = {"y": "positive"}
    events[0]["initial"]["y"] = -1.0
    with pytest.raises(ValueError, match="domain"):
        solver.predict(invalid, events)


def test_closed_form_and_no_silent_scaling_change():
    m, data, s, r = setup()
    x = solver.optimize(m, data, s, 6, 30)
    for term in x["equations"][0]["terms"]:
        if term["atom"][1] == ["y"]:
            assert term["gain"] == pytest.approx(-5.7, rel=1e-5)
    events = [inputs(row) for row in r]
    events[0]["time"] = [0.0] + [1.0e9 + k for k in range(16)]
    with pytest.raises(ArithmeticError, match="step"):
        solver.predict(x, events)
