"""Signed rate probes need a supported field, the right mesh and a checked readout."""

import numpy as np
import pytest

from scripts.route_replay import edges
from tests.test_shape_screen_typed import build

ca = pytest.importorskip("casadi")


def test_signed_edges_are_net_local_derivatives():
    z = ca.SX.sym("coordinates", 4)
    x, h, u, v = ca.vertsplit(z)
    field = ca.vertcat(2 * h + u - h * 3 + v - v, x**2 - 4 * h + u)
    values = np.array(
        [[1.0, -2.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
    )
    out = edges.derivatives(
        z, field, values, ["reading", "@memory", "force", "cancelled"]
    )
    table = {(e["source"], e["target"]): e for e in out["edges"]}
    assert len(table) == 8 and not out["constant_jacobian"]
    assert table["@memory", "reading"]["sign"] == "-"
    assert table["@memory", "reading"]["min"] == -1
    assert table["reading", "@memory"]["sign"] == "mixed"
    assert table["reading", "@memory"]["min"] == -4.0
    assert table["reading", "@memory"]["max"] == 2.0
    assert table["force", "@memory"]["sign"] == "+"
    assert not table["cancelled", "reading"]["active"]
    assert table["cancelled", "reading"]["sign"] == "zero"


def test_zero_visited_support_is_distinct_from_absent():
    z = ca.SX.sym("x", 2)
    data = edges.derivatives(z, z[1] ** 2, np.zeros((2, 3)), ["x", "u"])
    assert data["edges"][1]["sign"] == "zero"
    assert not data["edges"][1]["symbolic_zero"]
    assert data["edges"][0]["symbolic_zero"]
    with pytest.raises(edges.Unsupported, match="Nonsmooth"):
        edges.derivatives(z, ca.fabs(z[0]), np.zeros((2, 1)), ["a", "b"])
    with pytest.raises(ValueError, match="ambiguous"):
        edges.derivatives(z, z[0], np.ones((2, 2)), ["a", "a"])
    with pytest.raises(edges.Unsupported, match="identity"):
        edges._symbols(build())


def test_replay_uses_fine_grid_and_rejects_unchecked_adaptation(monkeypatch):
    record = {"method": "original", "equations": {"rk4_substeps": 4, "variables": {}}}
    assert edges.resolution(record, [{}], [{}]) == 8
    record.update(method="saved_fit", model={})
    monkeypatch.setattr(
        edges.recovery, "predict", lambda m, q: ({}, {"steps": q, "warnings": []})
    )
    assert edges.resolution(record, [8, 8], [{}, {}]) == 16
    with pytest.raises(edges.Unsupported, match="varying"):
        edges.resolution(record, [4, 8], [{}, {}])
    with pytest.raises(ValueError, match="Different"):
        edges.resolution(record, [4], [{"different": 1}])
