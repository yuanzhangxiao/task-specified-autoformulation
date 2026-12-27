"""Local hidden return effects, with uncertainty and equivalent coordinates."""

from fractions import Fraction

import numpy as np
import pytest

from scripts.mechanism_scope import return_effect as r


def slopes(source, target, a, b=None):
    return {"source": source, "target": target, "min": a, "max": a if b is None else b}


def check(edges):
    return r.indirect(
        "x", ("h", "k"), {(e["source"], e["target"]) for e in edges}, edges
    )


def test_weakening_with_opposite_signs_and_multiple_paths():
    a = check(
        [
            slopes("x", "h", -2, -1),
            slopes("h", "x", 1),
            slopes("k", "x", 2),
            slopes("x", "k", 0.125, 0.25),
        ]
    )
    b = check(
        [
            slopes("x", "h", 1, 2),
            slopes("h", "x", -1),
            slopes("k", "x", 2),
            slopes("x", "k", 0.125, 0.25),
        ]
    )
    assert a["direction"] == b["direction"] == "weakening"
    assert (a["lower"], a["upper"]) == (b["lower"], b["upper"]) == (-1.75, -0.5)
    assert check([slopes("h", "x", 1)])["direction"] == "no_two_edge_return"
    assert (
        check([slopes("x", "h", -1, 1), slopes("h", "x", -0.25)])["direction"]
        == "mixed_or_zero"
    )
    v = check([slopes("x", "k", -0.2), slopes("k", "x", -0.1)])
    assert v["direction"] == "reinforcing"
    assert v["lower"] <= Fraction(0.1) * Fraction(0.2) <= v["upper"]


def test_hidden_coordinate_mixing_preserves_the_sum():
    # A change of basis can alter individual paths while preserving their sum.
    a = np.array([[0.4, -1.0], [1.0, 1.0]])
    b = np.array([1.0, -1.0])
    c = np.array([0.4, 0.75])

    def assess(incoming, outgoing):
        return check(
            [
                row
                for z, u, v in zip(("h", "k"), incoming, outgoing, strict=True)
                for row in [slopes("x", z, float(u)), slopes(z, "x", float(v))]
            ]
        )

    before, after = assess(b, c), assess(a @ b, c @ np.linalg.inv(a))
    assert before["lower"] == pytest.approx(after["lower"])
    assert before["direction"] == after["direction"] == "weakening"


def test_exclude_algebraic_unbounded_and_missing_edges():
    e = slopes("x", "z", -0.25)
    with pytest.raises(ValueError, match="algebraic"):
        check([e | {"relation": "observed"}])
    with pytest.raises(ValueError, match="Invalid derivative"):
        check([e | {"max": float("inf")}])
    with pytest.raises(ValueError, match="Incomplete"):
        r.indirect("x", ("z",), {("z", "x"), ("x", "z")}, [e])
    with pytest.raises(ValueError, match="repeated"):
        check([e, e])
