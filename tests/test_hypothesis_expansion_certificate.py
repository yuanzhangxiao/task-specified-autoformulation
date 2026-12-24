"""Check every combination of categorical statements and a continuous gain."""

import itertools
from fractions import Fraction as Q

import pytest

from scripts.hypothesis_expansion import certificate as c
from scripts.hypothesis_expansion import rational as ar
from scripts.latent_predictions import first, signatures


def test_constructive_upper_bound_for_every_partial_statement():
    yes = 0
    triples = set()
    for values in itertools.product(*first.VALUES.values()):
        claim = dict(zip(first.VALUES, values, strict=True))
        found = c.control(claim)
        assert (c.restriction(claim) is None) == bool(found)
        if found:
            yes += 1
            triples.add(c.pattern(c.prediction(c.compile_family(found))))
            assert c.assess(claim, c.compile_family(found))["status"] == "certified"
            if "unknown" not in values:
                assert c.pattern(c.prediction(c.compile_family(found))) == values
    assert yes == 54 and len(triples) == 16
    # Verify every unspecified field as a projection, independently of the rules.
    projected = {
        tuple(s if use else "unknown" for s, use in zip(t, mask, strict=True))
        for t in triples
        for mask in itertools.product([False, True], repeat=3)
    }
    assert len(projected) == 54
    for values in itertools.product(*first.VALUES.values()):
        claim = dict(zip(first.VALUES, values, strict=True))
        assert (values in projected) == (c.restriction(claim) is None)


def test_reconstruct_old_predictions_and_aliases():
    for kind, row in c.original().items():
        f = c.compile_family(row)
        claim = signatures.signature(kind)
        assert c.prediction(f) == claim
        assert c.assess(claim, f)["status"] == "certified"
        # The same dynamics after changing latent, time and gain units.
        alias = c.compile_family(
            row | {"speed": "5", "drive": "2*" + row["drive"], "readout": "5*v"}
        )
        assert alias.key() != f.key() and alias.shape() == f.shape()
    base = c.original()["single"]
    new = c.compile_family(base | {"readout": "v**2/(1+3*v)"})
    alt = c.compile_family(base | {"readout": "(2*v)**2/(1+6*v)"})
    assert alt.shape() == new.shape()
    assert alt.shape() != c.compile_family(base | {"readout": "v**2/(1+6*v)"}).shape()


def test_direct_jump_and_memory_slope_are_different():
    claim = {"onset": "jump", "doubling": c.LESS, "after": "declining"}
    f = c.compile_family(c.original()["single"] | {"direct": "v/(1+v)"})
    result = c.assess(claim, f)
    assert result["contradictions"] == ["after"] and result["slope_after"]
    assert c.restriction(claim) == "edge_discontinuity"


def test_steep_at_low_amplitude_saturating_at_high_amplitude():
    claim = {"onset": "flat_tangent", "doubling": c.LESS, "after": "declining"}
    f = c.compile_family(c.original()["single"] | {"readout": "v**2/(1+v**2)"})
    result = c.assess(claim, f)
    assert result["status"] == "counterexample"
    assert result["unit"] and not result["grid"]
    assert result["counterexample"]["actual"] == c.MORE
    assert c.certify_doubling(f) is None
    assert c.restriction(claim) == "small_step"
    # A counterexample need not occur at a sampled scale.
    g = c.compile_family(c.original()["single"] | {"readout": "v**2/(1+.0001*v**2)"})
    test = c.assess(claim | {"doubling": c.MORE}, g)
    assert test["grid"] and test["status"] == "inconclusive"


def test_sign_polynomial_at_independent_positive_rational_points():
    rows = [v[2] for v in c.menu()]
    rows.append(
        c.compile_family(
            c.original()["single"]
            | {
                "drive": "v**2/(3+v**2)",
                "readout": "v/(1+v)",
                "direct": "(2*v+v**2)/(1+v)",
            }
        )
    )
    for f in rows:
        terms = c.doubling_polynomial(f)
        for x, g in itertools.product((Q(1, 21), Q(1), Q(43, 7)), (Q(3, 17), Q(9, 4))):
            y = g * f.drive(x)
            diff = ar.horner(tuple(ar.horner(p, x) for p in terms), y)
            sign = c.MORE if diff > 0 else c.LESS if diff < 0 else c.TWICE
            assert sign == f.doubling_at(x, g)
            assert c.certify_doubling(f) in (None, sign)


@pytest.mark.parametrize(
    "field,value",
    [
        ("speed", "0"),
        ("direct", "1"),
        ("drive", "1"),
        ("readout", "0"),
        ("stages", "more"),
        ("readout", "v*(v-1)"),
    ],
)
def test_unusable_families(field, value):
    with pytest.raises(ValueError):
        c.compile_family(c.original()["single"] | {field: value})
