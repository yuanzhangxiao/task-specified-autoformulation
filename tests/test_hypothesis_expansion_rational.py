"""Exact domain checks, including malformed answers and removable holes."""

from fractions import Fraction as Q

import pytest

from scripts.hypothesis_expansion import rational as ar


def test_precedence_reduction_signed_coefficients_and_powers():
    f = ar.parse("(v**2 + v)/(v + 1)")
    assert f == ar.parse("2*v/2") == ar.parse("v")
    assert ar.parse("1-2*v+v**2+0.0001")(Q(1)) == Q(1, 10000)
    assert ar.parse("1-2*v+v**2+.0001") == ar.parse("0.0001 + (1-v)**2")
    assert ar.parse("v / 2 * 3")(Q(3)) == Q(9, 2)
    assert ar.parse("v**2/(1+v**2)")(Q(2)) == Q(4, 5)
    assert ar.parse("(0-v)/(0-1)") == f
    ar.parse("0").check(optional=True)
    ar.parse("v**4/(v+1)**2").check()
    ar.parse("v*(v**2-2*v+1+.01)").check(speed=True)


@pytest.mark.parametrize(
    "s",
    [
        "v/v",
        "0/v",
        "v/(v-1)",
        "v/(1-2*v+v**2)",
        "v/(1-2*v+v**2+0.01-0.01)",
        "1/(v**2-9*v+5)",
        "(1/v)*v",
        "(v-1)/(v-1)",
        "v/0",
        "v**0",
        "v^2",
        "v**-1",
        "v**2**2",
        "(v**4)**3",
        "v[0]",
        "10v",
        "vv",
        "v + 100.1",
        "v**7",
        "v/ 1.",
        "v//2",
        "open('x')",
        "v()",
        "v+g",
        "",
        "v-",
        "(v",
        "v)",
        "v+v\n",
        "1 2",
        "." * 200,
        "v" * 10**4,
        "v#",
        "v.__class__",
        "🪐",
        "V",
        "v**.1",
        "1e4",
        "0011",
    ],
)
def test_untrusted_syntax_and_divisors(s):
    with pytest.raises(ValueError):
        ar.parse(s)


@pytest.mark.parametrize(
    "s", ["v/(1+v**2)", "v**3-3*v**2+3*v", "1", "0", "1-v", "v-v**2"]
)
def test_strict_derivative_everywhere(s):
    with pytest.raises(ValueError):
        ar.parse(s).check()


def test_sturm_counts_positive_domain_open_at_zero():
    for a in range(-5, 5):
        p = ar.parse(f"v**2*(v+{a + 5}-5)**2").num
        assert ar.positive(p) == (a >= 0)
    with pytest.raises(ValueError):
        ar.parse("v*(v-1)**2").check(speed=True)
