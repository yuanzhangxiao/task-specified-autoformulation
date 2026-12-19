"""Executable response terms respect measured starts and do not teacher-force."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import basis, language
from scripts.graph_release.topology import Fact
from tests.test_candidate_fitting import _case


def test_filter_matches_exact_ramp_and_changes_units_on_irregular_mesh():
    t = np.array([0.0, 0.00001, 0.2, 0.8, 2.0, 5.0])
    terms = np.column_stack([np.ones(len(t)), t])
    for k in (1, 4, 16):
        actual = basis._filter(t, terms, k, 1.0)
        f = -np.expm1(-k * t)
        np.testing.assert_allclose(actual.T, [f, t - f / k], atol=2e-14)
        np.testing.assert_allclose(
            actual, basis._filter(10 * t, terms, k, 10.0), atol=2e-14
        )
    np.testing.assert_allclose(
        basis._filter(t, terms, 0, 1.0).T, [t, t * t / 2], atol=1e-14
    )


def test_complete_graph_including_measured_starts_and_shared_modes():
    a = basis.Term("product", ("u", "w"), 4)
    b = basis.Term("linear", ("u",), 4)
    s = a.edit("y")
    assert s.resources == b.edit("y").resources
    f = (basis.base("y") | s.graph).support({"y"})
    assert Fact("w", "y", "memory") in f and Fact("u", "y", "delayed_path") in f
    g = basis.Term("linear", ("w",), -1).edit("y")
    now = (basis.base("y") | g.graph).support({"y"})
    assert Fact("w", "y", "memory") not in now and Fact("w", "y", "initial") in now
    with pytest.raises(ValueError):
        basis.Term.parse(["sin(__import__)", ["u"], 4])


def test_later_measured_parent_values_do_not_enter_forecast():
    train = _case()[2]
    for r in train:
        r["targets"]["pre"] = [2.0, 33.0, 11.0, -17.0]
    c = language.interpret(
        "Predict y, pre. Use observed initial values. pre must affect y.", train
    )
    info = basis.settings(train, c)
    parent = [{"output": "pre", "terms": [["linear", ["u"], 1]], "gains": [2.0]}]
    terms = (basis.Term("linear", ("pre",), 4),)
    expected = basis.features(train, c, info, terms, parent, 8)
    train[-1]["targets"]["pre"][-1] = 99.0
    np.testing.assert_equal(expected, basis.features(train, c, info, terms, parent, 8))
    assert expected[-1, 0] > expected[0, 0]
    with pytest.raises(ValueError, match="initial"):
        basis.grid(train[0], c, 8)
    c["domains"] = {"y": "nonnegative"}
    mesh = basis.grid(inputs(train[0]), c, 8)
    with pytest.raises(ValueError, match="domain"):
        basis.solve(
            mesh,
            [{"output": "y", "terms": [["one", [], 0]], "gains": [-10.0]}],
            info,
            c,
        )
