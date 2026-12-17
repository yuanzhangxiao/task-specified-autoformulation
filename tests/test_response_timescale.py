"""A pulse response can be revised while holding baseline dynamics fixed."""

from copy import deepcopy
from math import log

import numpy as np
import pytest

from autoformalism.research import candidate_fitting
from autoformalism.research import response_timescale as edit
from autoformalism.research import trajectory_function_fitting as solver


def _control():
    contract = {
        "mode": "system",
        "targets": ["flow"],
        "target_domains": {"flow": "nonnegative"},
        "external_inputs": ["rain", "lift"],
        "auxiliaries": [],
        "required_inputs": ["lift"],
        "directions": [],
        "required_paths": [],
        "requirements": [],
        "initialization_mode": "shared_causal_initialization",
    }
    params = {"baseRate": log(0.2), "boost": 2.0}
    spec = {
        "graph": {
            "variable_types": {"flow": "differential"},
            "sources": {"flow": ["flow", "lift", "rain"]},
            "initializers": {"flow": {"mode": "observed_initial", "channel": "flow"}},
        },
        "formula": {
            "equations": {
                "flow": "exp(baseRate)/2*(rain-flow)+boost*(lift-0) # parent"
            },
            "parameters": params.copy(),
            "initializers": {},
        },
        "evidence": {"assignments": []},
    }
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": list(range(8)),
            "inputs": {"rain": [1] * 8, "lift": [0, 0, 2 * i, 2 * i, 0, 0, 0, 0]},
            "targets": {"flow": [1, 1, 3, 5, 3, 2, 1, 1] if i else [1] * 8},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in range(2)
    ]
    pair = {
        "driver": "lift",
        "target": "flow",
        "start": 2,
        "on": "train_1",
        "off": "train_0",
        "observed": 4.0,
        "peak_time": 3.0,
        "mandatory": True,
        "informative": True,
        "adequate": False,
    }
    return contract, spec, rows, params, pair


def _curves(spec, params, rows):
    model = solver._Rollout(spec["graph"], spec["formula"], ["flow"], 8)
    rec = [model.record(r) for r in solver._rows(rows, "train")]
    return np.array(
        [y[0] for y, _ in model.run(rec, [params[n] for n in model.parameters])]
    )


def test_separate_timescale_embeds_original_and_preserves_zero_input():
    c, s, rows, p, pair = _control()
    before = deepcopy((c, s, rows, p, pair))
    child = edit.propose(c, s, rows, p, pair)
    assert (c, s, rows, p, pair) == before
    assert child == edit.propose(c, s, rows, p, pair)
    assert child == edit.propose(c, s, rows[::-1], p, pair)
    meta = child["revision"]
    rate = meta["rate_parameter"]
    updated = child["formula"]["parameters"]
    assert updated == p | {rate: log(0.5)}
    assert edit.active(child, updated)
    assert child["formula"]["initializers"][meta["state"]] == "0"
    assert meta["gain"] == "boost"
    assert not edit.discovery_checks.preflight(c, child, rows)["reasons"]
    original = _curves(s, p, rows)
    nested = updated | {rate: log(0.1)}
    np.testing.assert_allclose(
        _curves(child, nested, rows), original, atol=1e-13, rtol=0
    )
    changed = _curves(child, updated, rows)
    np.testing.assert_array_equal(changed[0], original[0])
    assert changed[1, -1] < original[1, -1]
    assert not edit.active(child, nested)
    for override in ({rate: 9999}, {rate: -9999}, {"baseRate": -9999}, {"boost": 0}):
        assert not edit.active(child, updated | override)
    # A separately integrated pulse against a constant background.
    compare = deepcopy(s)
    compare["formula"]["equations"]["flow"] = "exp(baseRate)*(rain-flow)+boost*lift"
    expected = _curves(compare, p | {"baseRate": updated[rate]}, rows)
    np.testing.assert_allclose(changed, expected, atol=1e-13, rtol=0)


def test_recovered_equations_can_pass_common_fitting_gates():
    c, s, rows, p, pair = _control()
    child = edit.propose(c, s, rows, p, pair)
    rows.append(deepcopy(rows[0]) | {"trajectory_id": "train_x"})
    rows[-1]["inputs"]["rain"] = [1, 3, 3, 4, 4, 3, 3, 3]
    for row, y in zip(
        rows, _curves(child, child["formula"]["parameters"], rows), strict=True
    ):
        row["targets"]["flow"] = y.tolist()
    result = candidate_fitting.fit_candidate(c, child, rows, calls_per_start=90)
    assert result["decision"]["action"] == "retain" and result["numerical_agreement"]
    assert edit.active(child, result["fit"]["parameters"])
    # Fitting and synthetic observation grids have different RK4 substep counts.
    assert result["nmse"] < 1e-8


def test_swapped_term_and_fresh_names():
    c, s, rows, p, pair = _control()
    s["formula"]["equations"]["flow"] = "lift*boost+exp(baseRate)*(rain-flow)"
    c["auxiliaries"].append("splitMemory0")
    for row in rows:
        row["auxiliaries"]["splitMemory0"] = [0] * 8
    child = edit.propose(c, s, rows, p, pair)
    assert child["revision"]["state"] != "splitMemory0"
    assert edit.active(child, child["formula"]["parameters"])


@pytest.mark.parametrize(
    "expr",
    [
        "exp(baseRate)*(rain-flow)+boost*(lift-1)",
        "exp(baseRate)*(rain-flow)+boost*(lift/2)",
        "exp(baseRate)*(rain-flow)+boost*lift*flow",
        "exp(baseRate)*(rain-flow)+(-boost)*lift",
        "exp(baseRate)*(boost*rain-flow)+boost*lift",
        "exp(baseRate)*(rain-flow+lift)+boost*lift",
        "baseRate*(rain-flow)+boost*lift",
        "exp(baseRate)*(rain-flow**2)+boost*lift",
    ],
)
def test_no_rewrite_when_rate_or_local_gain_is_uncertain(expr):
    c, s, rows, p, pair = _control()
    s["formula"]["equations"]["flow"] = expr
    assert edit.propose(c, s, rows, p, pair) is None


def test_forbidden_and_unobserved_or_recovered_responses_are_excluded():
    c, s, rows, p, pair = _control()
    for change in (
        {"balance": True},
        {"forbidden_inputs": ["lift"]},
        {"mode": "transfer"},
    ):
        assert edit.propose(c | change, s, rows, p, pair) is None
    for change in (
        {"mandatory": False},
        {"adequate": True},
        {"observed": 3},
        {"on": "train_x"},
    ):
        assert edit.propose(c, s, rows, p, pair | change) is None
    rows[1]["targets"]["flow"][-3:] = [3, 3, 3]
    assert edit.propose(c, s, rows, p, pair) is None
    rows[1]["trajectory_id"] = "val_001"
    with pytest.raises(ValueError, match="train"):
        edit.propose(c, s, rows, p, pair)
