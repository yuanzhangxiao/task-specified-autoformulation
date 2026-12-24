"""Whole-equation checks independent of the driver's name, scale or domain."""

from fractions import Fraction as Q

import pytest

from scripts.hypothesis_expansion import balance
from scripts.hypothesis_expansion import open_math as om


def pair(rate, output):
    return om.parse(rate, rate=True), om.parse(output, rate=False)


def test_factorization_recovers_the_actual_functions_exactly():
    p, h = pair("(x*g-(1+x)*z**3)/(1+x)", "z**2+x-x")
    assert om.contradiction(p, h) is None
    law = om.separate(p, h)
    assert law == balance.parse({"drive": "v/(1+v)", "loss": "v**3", "readout": "v**2"})
    assert law.drive(Q(7)) == Q(7, 8)
    assert om.separate(*pair("-z**3+g*x/(1+x)", "z*z")) == law
    assert om.separate(*pair("g*x-z**3+z*x", "z*z")) is None
    assert om.separate(*pair("x-z**3", "z*z")) is None
    assert om.separate(*pair("g*x-z**3", "z*z/(1+x)")) is None


@pytest.mark.parametrize(
    ("p", "h", "reason"),
    [
        ("g*x-z", "z", "nonzero_initial_slope"),
        ("g*x-z", "x+z", "onset_jump"),
        ("g*x-z", "z**2/(1+x)", "shutoff_jump_or_no_response"),
        ("1+g*x-z", "z**2", "nonzero_rest"),
        ("g*x*z-z", "z**2", "stationary_at_start"),
        ("g*x*z+g*x", "z**2", "no_decline_after_short_pulse"),
        ("-g*x-z", "z**2", "no_positive_start"),
        ("g*x-z", "-z**2", "negative_output"),
        ("g*x-z", "0", "no_output"),
    ],
)
def test_counterexamples(p, h, reason):
    assert om.contradiction(*pair(p, h)) == reason


@pytest.mark.parametrize(
    "expr",
    [
        "x**0",
        "g^2",
        "x**2**2",
        "1000*x",
        "x+",
        "z*z*(z**4)**4",
        "f(x)",
        "x.__class__",
        "0*(x/x)",
        "(x-1)/(x-1)",
        "(z-g)/(z-g)",
        "1/(z-z)",
        "x\n+z",
        "x" * 97,
        "x # z",
        "0.5e3",
        "z[0]",
        "xx",
    ],
)
def test_reject_unknown_tokens_holes_and_unbounded_syntax(expr):
    with pytest.raises(ValueError):
        om.parse(expr, rate=True)


def test_allow_positive_gain_and_sturm_checked_nonsingular_divisions():
    p = om.parse("g*x/((z-2)**2+1)-z**2/g", rate=True)
    assert p.fix((om.Z, 0), (om.G, 3)).as_map(0)(Q(1)) == Q(3, 5)
    with pytest.raises(ValueError):
        om.parse("g*z", rate=False)
    assert om.parse("x/(-1-z)", rate=False).same(om.parse("-x/(1+z)", rate=False))
    with pytest.raises(om.NotProved):
        om.parse("z/(1+(z-x)**2)", rate=True)


def test_rank_one_slices_preserve_sign_and_gain_without_claiming_identical_rates():
    rate, h = pair("(g*x-z**3)/(1+x+z)", "z**2*(1+x)/(x+1)")
    assert om.contradiction(rate, h) is None
    assert om.separate(rate, h) is None
    effective = om.effective(rate, h)
    assert effective == balance.parse({"drive": "v", "loss": "v**3", "readout": "v**2"})
    assert om.small_step(rate, h) == (1, 2, 3)
    assert om.effective(*pair("g*x+g*x**2*z-z**3", "z**2")) is None
    assert om.effective(*pair("z*x*g-z**3", "z**2")) is None
    assert om.effective(*pair("x*g-x*z**3", "z**2")) is None
    assert om.effective(*pair("x*g-z**3", "z**2+x")) is None


def test_small_step_ignores_only_terms_that_are_strictly_higher_order():
    assert om.small_step(*pair("g*x*(1-z)-z", "z*z")) == (1, 2, 1)
    assert om.small_step(*pair("g*x*(1-z)-z**2", "z*z")) == (1, 2, 2)
    assert om.small_step(*pair("g*x**2+x*z-z**2", "z*z")) is None
    assert om.small_step(*pair("g*x**2+x*z-z**3", "z*z")) is None
    assert om.small_step(*pair("g*x**2-x**2*z-z**3", "z*z")) == (2, 2, 3)
    assert om.small_step(*pair("g*x-z**2", "x+z")) is None
    assert om.small_step(*pair("g*x+z**2", "z*z")) is None


def test_equilibrium_proof_brackets_the_first_reachable_root_even_if_multiple():
    #  (3 z - 1)^2 (1 - z). A plain sign change would skip 1/3.
    a, b = om._first_equilibrium(tuple(map(Q, [1, -7, 15, -9])))
    assert a < Q(1, 3) < b and b - a <= Q(1, 2**22)
    x, y = om._first_equilibrium((Q(2), Q(0), Q(-1)))
    assert x * x < 2 < y * y
    assert om._first_equilibrium((Q(0), Q(1))) is None
    assert om._first_equilibrium((Q(100), Q(-100))) == (Q(1), Q(1))


def test_nonseparable_claims_get_independent_diagnostics():
    verdict = om.counterexample(*pair("g*x*(1-z)-z**2", "z**2"), exact=True)
    assert verdict["reason"] == "steady_doubling"
    lo, hi = map(Q, verdict["first"])
    assert lo <= hi and Q(verdict["second"][1]) < 2 * lo
    assert om.counterexample(*pair("g*x-z**2", "z*z"), exact=True) is None
    assert (
        om.counterexample(*pair("g*x-z**2", "z*z"), exact=False)["reason"]
        == "steady_doubling"
    )
    assert (
        om.counterexample(*pair("g*x-z/(1+z)", "z*z"), exact=False)["reason"]
        == "no_finite_equilibrium"
    )
    assert om.counterexample(*pair("g*x-z", "x+z"), exact=False) is None
