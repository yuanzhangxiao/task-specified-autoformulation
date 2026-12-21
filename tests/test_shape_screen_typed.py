"""Regression against the registered model including algebraic feedback."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.curve_families import positive
from scripts.shape_screen import flow, typed

pytest.importorskip("casadi")


def build(shared=False):
    case = positive.make("linear")["case"]
    spec = case["spec"]
    g, f = spec["graph"], spec["formula"]
    g["variable_types"].update(z="differential", vout="algebraic")
    g["initializers"]["z"] = {"mode": "value", "scope": "shared_training"}
    g["sources"].update(vout=["z"], z=["u", "z"])
    g["sources"]["y"].append("vout")
    f["equations"]["y"] += "+vout"
    f["equations"].update(z="u-abs(couple)*z", vout="abs(couple)*z")
    f["initializers"]["z"] = "fixed"
    f["parameters"].update(couple=0.8, fixed=0.25)
    if shared:
        spec["evidence"]["transfer"] = ["z", "vout"]
    labels = ["y", "vout"]
    aliases = {"z": "@z", "y": "y", "vout": "vout"}
    req = [inputs(e) for e in case["rows"]]
    return typed.compiler(spec, f["parameters"], labels, aliases, req)


def test_typed_readout_propagates_through_rhs():
    law = build()
    pred, levels, _ = flow.simulate(law, 2, theta=np.zeros(len(law.free)))
    assert len(law.point) == len(law.free) + 1
    assert pred[0][0, 1] == pytest.approx(0.2)
    site = [s.name for s in law.ports].index("vout")
    _, cols, _ = flow.simulate(law, 2, site, flow.slots(law, levels))
    assert np.linalg.norm(cols[0][:, 0, 0]) > 0
    assert np.linalg.norm(cols[0][:, 1, 0]) > 0


def test_shared_coefficient_cannot_get_independent_corrections():
    law = build(True)
    site = [s.name for s in law.ports].index("couple")
    port = law.ports[site]
    assert port.sources == ("@z",) and port.equations == ("@z", "vout")
    change = np.zeros(len(law.ports))

    def value():
        z, obs, _ = law.core([1, 1], [0, 0], law.point, change)
        return float(z[1]), float(obs[1])

    before = value()
    change[site] = 0.25
    after = value()
    assert after == pytest.approx([1.25 * x for x in before])
    assert sum(after) == pytest.approx(0)
