"""Exact dual arithmetic and safe dependency graph checks."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.joint_construction import bounds
from scripts.process_evidence import order
from tests.test_process_evidence_coordinates import single


def triangle():
    return [
        {
            "time": [0, 1, 2],
            "targets": {"position": [1, y, y]},
            "inputs": {"drive": u},
            "auxiliaries": {},
            "covariates": {},
        }
        for y, u in [(3.0, [0, 0, 0]), (2.0, [0, 1, 1]), (1.0, [0, 2, 2])]
    ]


def test_exact_dual_and_no_double_charging_with_secant_violations(monkeypatch):
    constraints = [(1, 0), (2, 0), (2, 1)]
    p = [3.0, 2.0, 1.0]
    cost, _ = order.projection(p, constraints)
    assert 2 >= cost > Fraction(199, 100)
    assert order.projection(p[::-1], constraints) == (0, True)
    monkeypatch.setattr(order, "nnls", lambda *a, **kw: (np.array([0.1, 1.9, 0.5]), 0))
    assert 0 <= order.projection(p, constraints)[0] <= 2
    with pytest.raises(ValueError):
        order.projection([2, 1], [(1, 0), (1, 1)])
    with pytest.raises(ValueError):
        order.projection([5.0], [(0, 0)])


def test_inverting_hidden_stock_establishes_order_until_a_sign_fails():
    b = single()
    rows = triangle()
    facts = bounds.observe(b, rows, clean=True)
    m = Model(
        ("stock",),
        (
            Flow(("+y1",), "level", ("u1",)),
            Flow(("-y1", "-z1"), "level", ("y1", "z1")),
            Flow(("+z1",), "level", ()),
            Flow(("-z1",), "level", ("z1",)),
        ),
    )
    assert order.orientation(m, facts, "u1") == {"u1": 1, "y1": 1, "z1": -1}
    cert = order.build(b, rows, {"position": 1.0}, clean=True)
    assert len(cert) == 2 and cert[0].details["violations"] == 6
    floor = order.bound(m, facts, cert)
    assert Fraction(66, 100) < floor <= Fraction(2, 3)
    assert floor == order.bound(m, facts, cert + cert)
    assert not order.bound(m, replace(facts, clean=False), cert)
    for flow in (Flow(("+z1",), "level", ("u1",)), Flow(("-y1",), "sin", ("z1",))):
        assert not order.bound(replace(m, flows=(*m.flows, flow)), facts, cert)
    nonmonotone = replace(
        m,
        flows=(
            m.flows[0],
            Flow(("-y1", "-z1"), "inhibit", ("y1", "y1", "z1")),
            *m.flows[2:],
        ),
    )
    assert not order.orientation(nonmonotone, facts, "u1")


def test_comparison_requires_full_prefix_and_common_preparation():
    b = single()
    rows = triangle()[:2]
    rows[0]["inputs"]["drive"] = [0, 1, 0]
    rows[1]["inputs"]["drive"] = [0, 0, 3]
    sd = {"position": 1}
    assert not order.build(b, rows, sd, clean=False)
    check = order.build(b, rows, sd, clean=True)
    assert check[0].floor == 0 and check[1].floor == Fraction(1, 8)
    rows[1]["targets"]["position"][0] = 1.01
    assert all(not v.floor for v in order.build(b, rows, sd, clean=True))
    rows[1]["time"][1] = 1.1
    assert not order.build(b, rows, sd, clean=True)
