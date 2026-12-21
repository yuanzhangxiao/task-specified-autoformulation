"""Positive identities, negative rank witnesses and inconclusive cases."""

from dataclasses import replace
from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np
import pytest

from scripts.equal_expansion import catalogue, family_space, membership, panel
from scripts.equal_expansion.membership import Probes, Term, certify, witness

pytest.importorskip("mpmath")


def test_identity_normalizes_division_orientation_and_sign():
    law = panel.Law("direction", 3, "sin", op="-", b=3, divisor=3)
    assert witness(law, [Term("sin(3*X-Y)", 1, (1, 0))]) == [(0, -1)]
    assert not witness(law, [Term("sin(3*X-Y)", 3, (1, 0))])
    assert not witness(law, [Term("sin(X-3*Y)", 1, (1, 0))])
    assert not witness(law, [Term("tanh(X-3*Y)", 1, (0, 1))])
    assert not witness(law, [Term("sin(X-3*Y)", 1, (1, 1))])
    with pytest.raises(ValueError):
        Term("sin(__import__('sys'))", 1, (0,))
    with pytest.raises(ValueError):
        Term("log(X)", 1, (0,))
    with pytest.raises(ValueError):
        Term("X", 2, (1,))
    with pytest.raises(ValueError):
        Term("X", 1, (2,))


def test_three_term_identity_needs_all_three():
    law = panel.Law("composition", 1, "square", "sigmoid", "identity", "-")
    terms = (
        Term("sigmoid(X)*sigmoid(Y)", 1, (0, 0)),
        Term("X*sigmoid(Y)", 1, (1, 0)),
        Term("X*Y", 3, (1, 1)),
    )
    for pair in combinations(terms, 2):
        assert not witness(law, pair)
    identity = witness(law, terms)
    assert dict(identity) == {0: 1, 1: -2, 2: Fraction(1, 9)}
    assert certify(Probes(12), (), [terms], [law]) == [[identity]]
    assert certify(Probes(12), (), [terms[:2], terms[2:]], [law]) == [[[]], [[]]]


def test_interval_evaluator_and_input_map_agree_with_simulation():
    probes = Probes(24)

    def midpoint(values):
        return np.array([float(v.mid) for v in values])

    x, y = np.array([[float(u) for u in pair] for pair in probes.xy]).T
    affine = np.array(list(map(midpoint, probes.affine())))
    np.testing.assert_allclose(np.tanh(affine[1:]), [x, y])
    for law in panel.draw():
        hv = midpoint(probes.truth(law))
        np.testing.assert_allclose(
            (hv - law._raw(0, 0)) * law.gain, law.value(x, y), atol=1e-12
        )
        if law.outer not in panel.OUTSIDE:
            term = Term(law.label(), law.scale, (0, 1))
            np.testing.assert_allclose(midpoint(probes.column(term)), hv)


def test_near_approximation_is_not_an_identity():
    law = panel.Law("direction", 1, "sin", divisor=3)
    term = Term("sin((X+Y)/3)", 1, (0, 1))
    rights = [law, replace(law, outer="tanh"), replace(law, outer="asinh")]
    result = certify(Probes(8), (), [(term,)], rights)
    assert result == [[[(0, 1)], [], []]]
    with pytest.raises(ArithmeticError, match="Rank not certified"):
        certify(Probes(10), (term, term), [(term,)], [law])
    with pytest.raises(ValueError):
        certify(Probes(3), (), [(term,)], [law])
    # Analytically proportional via tanh, but outside the symbolic normalizer.
    sigmoid = replace(law, outer="sigmoid", divisor=2, scale=1)
    other = Term("tanh(((X+Y)/2)/2)", 1, (0, 1))
    with pytest.raises(ArithmeticError, match="Unresolved membership"):
        certify(Probes(12), (), [(other,)], [sigmoid])


def test_full_span_reduces_only_proved_linear_dependencies():
    linear = Term("X", 1, (0,))
    curve = Term("X*tanh(X)", 1, (0,))
    dependent = Term("X*sigmoid(2*X)", 1, (0,))
    ratio = Term("X/(1+Y**2)", 1, (0, 1))
    assert membership.independent((linear, curve), (dependent, ratio)) == (ratio,)
    assert membership.independent((linear,), (dependent, ratio)) == (dependent, ratio)
    law = panel.Law("direction", 1, "sin")
    result = certify(
        Probes(10),
        (linear, curve),
        [(dependent,)],
        [law, replace(law, outer="atan")],
        [[1]],
    )
    assert result == [[[]]]


def test_family_enumeration_uses_declared_position_and_fallback():
    def inputs(names):
        return {
            k: {"text": f"tanh(({k}-(0.0))/(1.0))", "center": 0, "scale": 1}
            for k in names
        }

    opts = family_space.settings()
    assert {} in opts
    first = family_space.enumerate_blocks(inputs(("wind", "height")))
    assert first == family_space.enumerate_blocks(inputs(("z", "a")))
    assert len(first.common) == 48
    assert all(len(b) == 6 for b in first.unique)
    assert len(first.blocks["wider"]) > len(first.blocks["primary"])
    with pytest.raises(ValueError):
        family_space.enumerate_blocks(inputs(("wind",)))
    with pytest.raises(ValueError):
        family_space.groups([{}], {})
    with pytest.raises(ValueError, match="disagrees"):
        Term.read(
            {"family": "X", "arguments": ["h"], "scale": 1, "expression": "0"},
            inputs(("h", "g")),
        )


def test_integer_exclusion_and_singular_triple():
    # A parabola has no collinear triples. Two almost equal slopes are unresolved.
    size = 57
    step = catalogue.UNIT // 10000
    points = [(step, step * i, step * i**2) for i in range(size)]
    assert catalogue.exclude_triples(points)["triples_excluded"] == comb(size, 3)
    with pytest.raises(ArithmeticError, match="Overlapping"):
        catalogue.exclude_triples([*points, (step, 100 * step, 100 * step)])
    with pytest.raises(ArithmeticError, match="Small minor"):
        catalogue.exclude_triples([points[0], *points])
    with pytest.raises(ValueError):
        catalogue.exclude_triples(points[:2])
    with pytest.raises(ArithmeticError, match="Unresolved projection"):
        catalogue._point([Probes(1).iv.mpf(0)] * 3)


def test_catalogue_check_resume_and_new_inputs(tmp_path):
    terms = (
        Term("X*Y", 1, (0, 1)),
        Term("sin(X)", 1, (0,)),
        Term("tanh(Y+X)", 1, (0, 1)),
    )
    truth = panel.Law("composition", 1, "identity", op="*")
    laws = (truth, replace(truth, outer="atan"))
    saved = catalogue.check(tmp_path, "plan", terms, laws, 1)
    assert list(saved["included"]) == ["0"]
    assert list(saved["excluded"]) == ["1"]
    assert saved == catalogue.check(tmp_path, "plan", terms, laws, 1)
    with pytest.raises(ValueError, match="Checkpoint plan"):
        catalogue.check(tmp_path, "plan", terms, laws, 1, membership.SEED + 1)
