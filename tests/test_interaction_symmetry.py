"""Numerical symmetry checks must use one binding and only after training."""

import pytest

from scripts.interaction_evidence import symmetry


def test_centering_even_odd_and_exchange():
    test = symmetry.behavior
    assert test("sigmoid(X*Y)", 3, ("a", "b")) == ("odd", "odd", "even")
    assert test("X/(1+Y**2)", 1, ("b", "a")) == ("even", "odd", "odd")
    assert test("X+Y", 1, ("a", "b")) == ()
    assert test("X*Y", 3, ("b", "b")) == ()
    assert test("sin(X-Y)", 1, ("a", "b")) == ("neither", "neither", "odd")
    with pytest.raises(ValueError):
        test("unknown(X*Y)", 3, ("a", "b"))


def test_sign_support_requires_positive_strict_win():
    evidence = {
        "reversal": {
            "X": {"even": 0.6, "odd": 0.8},
            "Y": {"even": 0.9, "odd": 0.9},
            "both": {"even": -0.2, "odd": -0.5},
        }
    }
    actual, indicated = symmetry.indicators("X*Y", evidence)
    assert actual == {"X": "odd", "Y": "odd", "both": "even"}
    assert indicated == {"X": "odd"}
    assert not symmetry.admits(["X*Y**2", "X+Y", "X**2"], actual)
    assert symmetry.admits(["X*Y**2"], indicated)
    assert symmetry.admits(["sin(X*Y)"], actual)
    with pytest.raises(ValueError):
        symmetry.admits(["X*Y"], {})
    with pytest.raises(ValueError):
        symmetry.indicators("X+Y", evidence)


def test_no_symmetry_no_vote():
    cases = {
        "abc": {
            "truth": "tanh(sin(X)-Y**2)",
            "clue": {},
            "answers": {"plain": {"forms": ["X*Y"]}},
        }
    }
    (record,) = symmetry.evaluate(cases, ("x", "y"))
    assert record["true_signs"] == {"Y": "even"}
    assert not record["indicated"] and record["matches"]["plain"] is None
    cases["abc"]["clue"] = {
        "pair": ["y", "x"],
        "reversal": {"X": {"even": 0.4, "odd": 0.1}},
    }
    with pytest.raises(ValueError, match="order"):
        symmetry.evaluate(cases, ("x", "y"))
    (row,) = symmetry.evaluate(cases, ("y", "x"))
    assert row["preferred"] == {"X": "even"} and not row["indicated"]
