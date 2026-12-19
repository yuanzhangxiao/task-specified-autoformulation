"""Data-derived operators for diagnosing misses of the first graph library."""

import numpy as np
import pytest

from scripts.graph_release import basis, language
from scripts.graph_release import flow_terms as terms
from scripts.graph_release.topology import Fact
from tests.test_graph_release_construct import PROMPT, records


def test_constant_and_linear_convolution_use_measured_intervals():
    t = np.r_[0.0, 0.000001, 0.8, 1.7, 3.0]
    u, v = terms._filter(t[:-1], t[1:], np.diff(t), 2.0)
    wanted = t + np.expm1(-2 * t) * 0.5
    np.testing.assert_allclose(u, wanted[:-1], atol=1e-13)
    np.testing.assert_allclose(v, wanted[1:], atol=1e-13)
    delta = np.full(12, 0.2)
    _, end = terms._filter(np.ones(12), np.ones(12), delta, 3.0)
    np.testing.assert_allclose(end, 1 - np.exp(-3 * np.cumsum(delta)))


def test_sampling_conventions_and_distinct_hidden_drivers():
    r = records()
    c = language.interpret(PROMPT, r)
    info = terms.geometry(c, r, basis.settings(r, c))
    a = terms.design(r, c, info, "y", "left")
    b = terms.design(r, c, info, "y", "linear")
    mode = terms.Atom("linear", ("u",))
    ix = a.atoms.index(mode)
    assert a.x[0, ix] == 0 and b.x[0, ix] > 0
    node = terms.Atom("product", ("u", "v"), "serial", True)
    facts = node.edit("y", 1).graph.support({"y"})
    assert Fact("u", "y", "delayed_path") in facts
    assert Fact("v", "y", "delayed_path") in facts
    assert terms.Atom.parse(node.key()) == node
    with pytest.raises(ValueError):
        terms.Atom("code")
    with pytest.raises(ValueError):
        terms.design(r, c, info, "y", "unknown")
    assert a.x.shape[1] == len(a.atoms)
    assert np.isfinite(a.x).all()
