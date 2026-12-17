"""Calibrate the conditional upper bound on known linear pulse responses."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from autoformalism.research import (
    area_bound,
    indirect_refit,
    indirect_route,
    response_area,
)
from tests.test_indirect_refit import _study


def _data():
    c, s, train, timing = _study()
    pair = timing["conflict"]
    edit = indirect_route.propose(
        c,
        s,
        driver=pair["driver"],
        target=pair["target"],
        parameters=timing["report"]["fit"]["parameters"],
    )
    engine = indirect_refit._engine(c, edit["spec"], train, 4)
    proposal = timing["proposal"] | {
        "gains": timing["proposal"]["target_gains"],
        "parameters": edit["parameters"],
    }
    area, _ = response_area.prepare(engine, timing, edit["downstream"])
    return engine, proposal, pair, area


def test_exclusion_depends_on_frozen_loss():
    engine, proposal, pair, area = _data()
    honest = area_bound.assess(engine, proposal, pair, area, 2.0)
    assert not honest["excluded"]
    assert honest["upper"] >= honest["protected_upper"] >= 1.0
    proposal["parameters"] = proposal["parameters"] | {"read": 0.1}
    weak = area_bound.assess(engine, proposal, pair, area, 2.0)
    assert weak["excluded"] and weak["upper"] == pytest.approx(0.24)
    assert [g["steps"] for g in weak["grids"]] == [4, 8]
    assert weak["upper"] == max(g["upper"] for g in weak["grids"])
    assert (
        area_bound.assess(engine, proposal, pair, replace(area, channel=1), 2.0) is None
    )
    assert area_bound.assess(engine, proposal, pair, area, np.inf) is None


def test_corner_bound_includes_offset_and_signed_weights():
    design = np.array([[0.3, 1.0, 2.0], [-0.8, 1.3, 0.8], [0.1, -1.5, -0.2]])
    answer = area_bound._bound(design, 0.03)
    for key, cap in [("upper", 0.2), ("protected_upper", 0.03)]:
        corners = []
        for target in product([1 - cap, 1 + cap], [0.8, 1.2]):
            z = np.linalg.solve(design[:2, 1:], target - design[:2, 0])
            corners.append(design[2, 0] + design[2, 1:] @ z)
        assert answer[key] == pytest.approx(max(corners))


@pytest.mark.parametrize(
    "change", ["nonlinear", "off", "initial", "shared", "duplicate", "wrong_rate"]
)
def test_uncertified_design_abstains(change):
    engine, proposal, pair, area = _data()
    formula = engine.spec["formula"]
    rhs = formula["equations"]
    if change == "nonlinear":
        rhs["flow"] += " + direct*slow"
    elif change == "off":
        rhs["flow"] += " + direct"
    elif change == "initial":
        formula["initializers"]["split"] = "2"
    elif change == "shared":
        rhs["stock"] += " + q"
    elif change == "duplicate":
        proposal["gains"] = ["direct", "direct"]
    else:
        proposal["rate_parameter"] = "direct"
    assert area_bound.assess(engine, proposal, pair, area, 2.0) is None


def test_conditioning_and_weak_directions():
    v = np.ones((3, 3))
    assert area_bound._bound(v, 0.1) is None
    v[0, 1] += 1e-10
    assert area_bound._bound(v, 0.1) is None
    v[0, 1] = np.inf
    assert area_bound._bound(v, 0.1) is None
