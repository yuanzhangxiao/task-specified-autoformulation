"""Exact response claims for a broader loss than linear relaxation."""

from fractions import Fraction as Q

import pytest

from scripts.hypothesis_expansion import balance as b
from scripts.hypothesis_expansion.certificate import LESS, MORE, TWICE

CLAIM = {"onset": "flat_tangent", "after": "declining", "doubling": LESS}


def law(x="v", r="v**2", a="v**2"):
    return b.parse({"drive": x, "loss": a, "readout": r})


@pytest.mark.parametrize(
    ("x", "r", "a", "sign"),
    [
        ("v", "v**2", "v**2", TWICE),
        ("v/(1+v)", "v**2", "v**2", LESS),
        ("v", "v**2/(1+v**2)", "v**2", LESS),
        ("v", "v**2", "v**2+v**3", LESS),
        ("v", "v**2+v**3", "v**2", MORE),
        ("v", "v**2", "v**3", LESS),
        ("v**2", "v**2", "v**4", TWICE),
        ("v", "v**2/(1+v**2)", "v**3", LESS),
        ("v", "v**3", "v**4", LESS),
        ("v", "v**2+v**4", "v**2+v**4", TWICE),
    ],
)
def test_ratio_proof(x, r, a, sign):
    fam = law(x, r, a)
    assert b.certify_doubling(fam) == sign
    for word in (TWICE, LESS):
        yes = b.assess(CLAIM | {"doubling": word}, fam)["status"] == "certified"
        assert yes == (sign == word)


def test_finite_counterexample_has_exact_valid_interval():
    fam = law(x="v/(1+v)", r="v**2+v**3")
    assert b.certify_doubling(fam) is None
    status = b.assess(CLAIM, fam)
    assert status["status"] == "finite_counterexample"
    values = {k: Q(v) for k, v in status["counterexample"].items()}
    x, g, z, low, high = [values[k] for k in ("x", "gain", "z", "lower", "upper")]
    assert fam.loss(z) == g * fam.drive(x)
    assert fam.loss(low) <= g * fam.drive(2 * x) <= fam.loss(high)
    assert fam.readout(low) >= 2 * fam.readout(z)


def test_obstruction_normalization_and_scope():
    for word in (TWICE, LESS):
        c = CLAIM | {"doubling": word}
        assert b.assess(c, b.parse(b.witness(c)))["status"] == "certified"
    assert b.assess(CLAIM, law(a="v"))["status"] == "incompatible_small_step"
    assert b.assess(CLAIM, law(r="v"))["status"] == "nonzero_initial_slope"
    assert (
        law(r="4*v**2", a="2*v**2+4*v**3").shape()
        == law(x="2*v", a="v**2+v**3").shape()
    )
    assert law(r="4*v**2", a="v**2+v**3").shape() != law(a="v**2+v**3").shape()
    with pytest.raises(ValueError, match="Bounded"):
        law(a="v**2/(1+v**2)")
    with pytest.raises(ValueError, match="Unexpected"):
        b.assess(CLAIM | {"after": "rising"}, law())
    with pytest.raises(ValueError, match="eligible"):
        b.witness(CLAIM | {"after": "rising"})
