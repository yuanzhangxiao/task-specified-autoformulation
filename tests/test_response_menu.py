"""Training response evidence, conservative abstentions and nested term masks."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import response_menu as m
from autoformalism.staged_topology import content_hash
from tests.test_double_peak import _parent


def trace(i, dose, *, early=False, late=False, fitted=False, width=5):
    time = np.arange(81)
    knots = [0, 15, 25, 48, 80]
    first = 30 * (1 + 0.1 * dose * early)
    second = 50 * (1 + 0.1 * dose * late)
    y = 100 + dose * np.interp(time, knots, [0, first, first - 2, second, 0])
    p = 200 + dose * np.interp(time, knots, [0, 30, 40, 50, 0])
    return m.witness(f"train_arbitrary{i}", dose, width, y, y if fitted else p, y)


def request(rows, **options):
    return m.nominate(
        rows, **({"memory": True, "settled": True, "available": True} | options)
    )


@pytest.mark.parametrize(
    "early,late", [(True, True), (False, True), (True, False), (False, False)]
)
def test_nonlinear_terms_are_requested_by_phase(early, late):
    rows = [trace(i, d, early=early, late=late) for i, d in enumerate([1, 3, 5])]
    result = request(rows)
    assert result["first"]["request"] is early
    assert result["main"]["request"] is late
    kinds = {item["kind"] for item in result["menu"]}
    assert ("transient_product" in kinds) is early
    assert ("sustained_square" in kinds) is late
    assert ("product_and_square" in kinds) is (early and late)
    assert "two_components" in kinds
    assert ("existing_quadratic" in kinds) is (early or late)


def test_missed_shifted_pulses_share_one_vote_and_disagreement_abstains():
    rows = [trace(i, 3) for i in range(5)]
    assert request(rows)["menu"] == []
    rows.append(trace(6, 1))
    assert request(rows)["loads"] == 2
    assert request(rows)["first"]["request"] is False
    assert request([*rows, trace(7, 3, fitted=True)])["menu"] == []
    with pytest.raises(ValueError, match="unique"):
        request(rows + rows)


def test_check_availability_before_suggesting_an_edit():
    rows = [trace(i, i + 1, width=9) for i in range(3)]
    assert request(rows, settled=False)["reason"] == "check_numerics_first"
    assert request(rows, available=False)["menu"] == []
    assert request([*rows, trace(4, 4)])["menu"] == []
    assert {x["family"] for x in request(rows, memory=False)["menu"]} == {
        "control",
        "glucose",
        "meal2",
    }
    rows[0]["driver_active"] = False
    assert request(rows)["menu"] == []
    assert request([])["menu"] == []


def test_no_reversal_or_parent_match_no_proposal():
    rows = [trace(i, i + 1, fitted=True) for i in range(3)]
    a = np.ones(40)
    rows.append(m.witness("train_x", 1, 5, a, a, a))
    assert request(rows)["menu"] == []
    with pytest.raises(ValueError, match="training"):
        m.witness("validation_0", 1, 5, a, a, a)
    with pytest.raises(ValueError, match="training"):
        m.witness("train_0", 1, 5, a, np.full(40, np.nan), a)


def test_existing_shifted_reversal_calls_for_retiming_before_new_states():
    t = np.arange(81)
    y = np.interp(t, [0, 15, 25, 48, 80], [0, 30, 25, 50, 0])
    pred = np.interp(t, [0, 27, 37, 60, 80], [0, 30, 25, 50, 0])
    assert pred[15] < pred[25]
    event = m.witness("train_shifted", 1, 5, y, pred, y)
    assert event["reason"] == "forecast_already_has_post_pulse_reversal"
    assert event["missed"] is False


def test_lower_every_mask_and_preserve_parent_equations_and_support():
    rows = [trace(i, d, early=True, late=True) for i, d in enumerate([1, 3, 5])]
    parent = _parent()
    original = deepcopy(parent)
    for option in request(rows)["menu"]:
        (_, item, _), prior = m.child(parent, option)
        formula = item["spec"]["formula"]
        names = {k for k in formula["parameters"] if k.startswith("shapeGain")}
        assert names == {f"shapeGain{i}" for i in option["gains"]}
        assert all(prior["fit"]["parameters"][k] == 0 for k in names)
        assert prior["fit"]["formula_sha256"] == content_hash(formula)
        assert item["support"] == original[0][1]["support"]
        for name, expr in original[0][1]["spec"]["formula"]["equations"].items():
            if name != "I":
                assert formula["equations"][name] == expr
    assert parent == original
    with pytest.raises(ValueError, match="gain mask"):
        m.child(parent, {"family": "glucose", "gains": [True, 2]})
