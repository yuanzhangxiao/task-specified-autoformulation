"""Fitting budget and law identity are independent of the origin of the formula."""

import pytest

from autoformalism.staged_topology import content_hash
from scripts.hypothesis_expansion import certificate as c
from scripts.hypothesis_expansion import refit


def test_fit_key_deduplicates_equal_functions_but_binds_graph_and_fitter():
    spec = c.original()["single"] | {"drive": "v**2"}
    label = "law_" + content_hash(c.compile_family(spec).key())[:20]
    alias = spec | {"drive": "v*v"}

    def key(row, graph="a", code="stable"):
        return refit.cache_key(graph, "parent", row, label, {"code": code})

    assert key(spec) == key(alias)
    assert key(alias) != key(spec, graph="b") != key(spec, code="changed")
    with pytest.raises(ValueError):
        key(spec | {"drive": "v**3"})
    with pytest.raises(ValueError):
        refit.simulate(None, None, spec, rows=[], params=[0, 0])


def test_graph_fits_are_qualified_and_shared_locally():
    menu = {
        "mapping": {"a": "inlet", "b": "outlet"},
        "roles": {
            "inlet": {"arm_a": ["a1"], "arm_b": ["a1"]},
            "outlet": {"arm_a": ["b1"], "arm_b": []},
        },
        "library": {"a1": 1, "b1": 2},
    }
    assert refit.allocation(menu) == {"a": {"a1": 1}, "b": {"b1": 2}}
    menu["roles"]["inlet"]["arm_b"] = ["single"]
    with pytest.raises(ValueError):
        refit.allocation(menu)
