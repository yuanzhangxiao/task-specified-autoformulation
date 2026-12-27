"""Independent sign comparisons after renaming and reversing public and hidden roles."""

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest

from scripts.mechanism_effects import anonymous, measure, routes, traces, variations
from scripts.mechanism_effects.directions import Bounds
from scripts.mechanism_effects.walks import NEG, POS
from tests.test_mechanism_effects_variations import linear


def test_permuted_signs_and_effects_match_with_anonymous_labels():
    s = linear([1, -2], [0, 0], [1, 3], [[-1, 0], [0, -2]])
    domain = Bounds(
        {
            ("a", "v"): POS,
            ("a", "a"): NEG,
            ("z", "z"): NEG,
            ("w", "w"): NEG,
            ("z", "v"): POS,
            ("w", "v"): POS,
            ("a", "z"): POS,
            ("a", "w"): NEG,
        },
        ("z", "w"),
        {},
    )
    alt, other, names = anonymous.reorder(s, domain)
    assert other.hidden == (names["w"], names["z"]) and alt.sources == (
        names["a"],
        names["v"],
    )
    lo, hi = [variations.integrate(s, steps) for steps in (4, 8)]
    original = measure.report(s, measure.Pair(lo, hi, 0.0, 8, 0.0), domain)
    wires = routes.split(s, domain, 8)
    ref = traces.summarize(s, hi)
    result = anonymous.check(s, domain, original, wires, ref)
    assert result["pairs"] == result["traces"] == 2
    assert result["permuted"] and result["mismatches"] == 0
    assert result["routes"] == 1 and result["max_discrepancy"] < 1e-12
    ref["rows"][0]["series"]["local"][0] += 1
    assert anonymous.check(s, domain, original, wires, ref)["max_discrepancy"] > 0
    with pytest.raises(ValueError, match="Incomplete effect"):
        anonymous.check(s, domain, {"pairs": []}, wires, None)


def test_static_and_measured_ports_are_not_interchanged():
    s = linear([1], [0], [1], [[-1]])
    u = ca.SX.sym("external", 3)
    x = ca.SX.sym("hidden", 1)
    cols = np.vstack([s.left, s.left * 4, s.left * 5])
    s = replace(
        s,
        x=x,
        signals=u,
        start=s.start[1:],
        left=cols,
        right=cols,
        rhs=-x + u[1],
        observation=x + 2 * u[0] - u[2],
    )
    v, _, keys = anonymous.reorder(s, None)
    assert v.sources == (keys["v"],) and v.measured == 0
    assert v.left[:, 0].tolist() == [1.0, 5.0, 4.0]
    for attr in ("predictions", "free"):
        np.testing.assert_allclose(
            getattr(variations.integrate(s, 8), attr),
            getattr(variations.integrate(v, 8), attr),
        )
    with pytest.raises(ValueError, match="Aliased"):
        anonymous.reorder(s, Bounds({}, s.u, {}))
