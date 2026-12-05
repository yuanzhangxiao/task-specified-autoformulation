from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.constant_input_turns import constant_input_turns
from autoformalism.research.memory_turn_constraints import audit_turns, turn_constraints


def event(values, name="train_alpha", supplied=None):
    return {
        "id": name,
        "time": list(range(len(values))),
        "targets": {"q": values},
        "supplied": {"actuator": [1] * len(values) if supplied is None else supplied},
    }


def trigger(rows, error=1.0):
    return constant_input_turns(
        rows,
        "q",
        supplied_names=["actuator"],
        interpolation="continuous_piecewise_linear",
        exact_observations=True,
        min_uniform_error=error,
    )


def test_margin_and_independent_audit_use_both_directions_on_every_hold():
    first = event([20, 24, 14, 9, 5, 8], supplied=[0, 0, 0, 1, 1, 1])
    second = event([4, 7, 3], "train_beta")
    fitting = [second, first]
    cs = turn_constraints(fitting, "q", trigger(fitting))
    assert [
        (r["event"], r["first"], r["last"], r["sign"], r["minimum_change"]) for r in cs
    ] == [
        ("train_alpha", 0, 1, 1, 2),
        ("train_alpha", 1, 2, -1, 8),
        ("train_alpha", 3, 4, -1, 2),
        ("train_alpha", 4, 5, 1, 1),
        ("train_beta", 0, 1, 1, 1),
        ("train_beta", 1, 2, -1, 2),
    ]
    assert cs == turn_constraints([first, second], "q", trigger(fitting))
    curves = {r["id"]: r["targets"]["q"] for r in fitting}
    audit = audit_turns(cs, curves)
    assert audit["passed"] and audit["endpoint_envelope_passed"]
    assert audit["maximum_shortfall"] == 0.0

    # Adding a common offset preserves a change and all signed inequalities.
    audit = audit_turns(cs, {k: np.asarray(v) + 30 for k, v in curves.items()})
    assert audit["passed"] and not audit["endpoint_envelope_passed"]

    # A rising curve can pass the direction check with insufficient amplitude.
    curves["train_beta"] = [0, 0.5, -3.5]
    audit = audit_turns(cs, curves)
    assert audit["direction_passed"] and not audit["passed"]
    assert audit["maximum_shortfall"] == 0.5


def test_interval_constraint_is_necessary_and_sharp_on_its_endpoints():
    rows = [event([10, 14, 4])]
    cs = turn_constraints(rows, "q", trigger(rows))
    # Simultaneously achieve both margins at equality with pointwise errors ±1.
    audit = audit_turns(cs, {"train_alpha": [11, 13, 5]})
    assert audit["passed"] and audit["endpoint_envelope_passed"]
    assert [r["margin_slack"] for r in audit["rows"]] == [0, 0]
    for perturbation in np.random.default_rng(310).uniform(-1, 1, size=(100, 3)):
        pred = np.array([10, 14, 4]) + perturbation
        sample = audit_turns(cs, {"train_alpha": pred})
        assert sample["passed"] and sample["endpoint_envelope_passed"]


def test_direction_stays_strict_for_tiny_positive_margin_against_large_offset():
    y = [1e5, 1e5 + 1e-6, 1e5]
    rows = [event(y)]
    cs = turn_constraints(rows, "q", trigger(rows, error=4.999e-7))
    assert 0 < cs[0]["minimum_change"] < 1e-9
    audit = audit_turns(cs, {"train_alpha": [1e5] * 3})
    assert not audit["passed"] and not audit["direction_passed"]
    assert all(not r["passed"] for r in audit["rows"])
    assert all(
        r["margin_tolerance"] <= 1e-8 * r["minimum_change"] for r in audit["rows"]
    )


def test_no_material_reversal_leaves_no_constraints_and_no_feasibility_claim():
    rows = [event([2, 4, 3])]
    assert turn_constraints(rows, "q", trigger(rows)) == []
    res = audit_turns([], {})
    assert not res["applicable"] and not res["passed"]
    assert res["maximum_shortfall"] is None


@pytest.mark.parametrize("stale", ["omitted", "altered", "reassigned"])
def test_registration_refuses_wrong_fitting_panel_or_stale_witness(stale):
    rows = [event([2, 6, 3])]
    receipt = deepcopy(trigger(rows))
    if stale == "omitted":
        receipt["witnesses"].clear()
    elif stale == "altered":
        receipt["witnesses"][0]["rise"]["indices"] = [0, 2]
    else:
        receipt["witnesses"][0]["event"] = "val_013"
    with pytest.raises(ValueError, match="disagrees"):
        turn_constraints(rows, "q", receipt)


@pytest.mark.parametrize("bad", [[1, 2], [1, np.inf, 3], [[3, 4, 3]]])
def test_bad_forecast_cannot_pass_audit(bad):
    rows = [event([1, 4, 0])]
    cs = turn_constraints(rows, "q", trigger(rows))
    with pytest.raises(ValueError):
        audit_turns(cs, {"train_alpha": bad})
    with pytest.raises(ValueError, match="ordered fitting-event"):
        audit_turns(cs, {"test_alpha": [2, 4, 3]})
