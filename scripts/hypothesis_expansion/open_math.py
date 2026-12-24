"""Certify two whole equations without executing text or assuming a balance.

Use a rational polynomial ring whose indeterminates are fixed in code.
The text parser only recognizes small constants and the registered operators.
The sign rule for denominators is sufficient, so unproved domains stay separate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction as Q

from sympy import QQ
from sympy.polys.rings import PolyElement, ring

from . import balance
from . import rational as ar

RING, X, Z, G = ring("x,z,g", QQ)
TOKEN = re.compile(r"(?:[0-9]{1,3}(?:\.[0-9]{1,4})?|\.[0-9]{1,4}|[xzg]|\*\*|[+*/()-])")


class NotProved(ValueError):
    """The domain check did not prove a denominator was everywhere nonzero."""


def fixed_sign(p: PolyElement) -> int:
    """Strict sign on x,z >= 0 and g > 0 by coefficients or a univariate test."""
    if not p:
        raise ValueError("Identically zero divisor")
    for sign in (1, -1):
        if all(c * sign > 0 for c in p.values()) and any(i == j == 0 for i, j, _ in p):
            return sign
    for i in range(3):
        if all(sum(key) == key[i] for key in p):
            u = coeffs(p, i)
            for sign in (1, -1):
                if (i == 2 or u[0]) and ar.positive(ar.scale(u, sign)):
                    return sign
    raise NotProved("Denominator sign unproved")


def coeffs(p: PolyElement, i: int) -> ar.Poly:
    """Univariate polynomial, including zero."""
    u = [Q(0)] * (ar.LIMIT + 1)
    for key, v in p.items():
        if sum(key) != key[i] or key[i] > ar.LIMIT:
            raise ValueError("Not a bounded univariate polynomial")
        u[key[i]] = Q(int(v.numerator), int(v.denominator))
    return ar.trim(u)


@dataclass(frozen=True)
class Formula:
    top: PolyElement
    bottom: PolyElement

    def __post_init__(self):
        for p in (self.top, self.bottom):
            if any(sum(key) > ar.LIMIT for key in p):
                raise ValueError("Excess total degree")
            for v in p.values():
                if (
                    max(int(v.numerator).bit_length(), int(v.denominator).bit_length())
                    > 256
                ):
                    raise ValueError("Oversized rational")

    def op(self, other: Formula, op: str) -> Formula:
        a, b, c, d = self.top, self.bottom, other.top, other.bottom
        if op == "*":
            return Formula(a * c, b * d)
        if op == "/":
            sign = fixed_sign(c)
            return Formula(sign * a * d, sign * b * c)
        if op == "+":
            return Formula(a * d + b * c, b * d)
        if op == "-":
            return Formula(a * d - b * c, b * d)
        raise ValueError("Unknown operation")

    def fix(self, *args) -> Formula:
        n, d = self.top, self.bottom
        for sym, val in args:
            n, d = n.subs(sym, val), d.subs(sym, val)
        return Formula(n, d)

    def as_map(self, i: int, sign: int = 1) -> ar.Map:
        return ar.Map(*ar.canonical(coeffs(self.top * sign, i), coeffs(self.bottom, i)))

    def same(self, other: Formula) -> bool:
        return self.top * other.bottom == other.top * self.bottom


class Reader(ar.Reader):
    """Reuse precedence. Keep a separate whitelist for rate and readout."""

    def __init__(self, text: str, rate: bool):
        if not isinstance(text, str) or not 1 <= len(text) <= 96 or not text.isascii():
            raise ValueError("Invalid formula size")
        tokens = TOKEN.findall(text)
        if not 1 <= len(tokens) <= 64 or "".join(tokens) != text.replace(" ", ""):
            raise ValueError("Invalid token")
        self.variables = {"x": X, "z": Z}
        if rate:
            self.variables["g"] = G
        self.tokens = iter(tokens)
        self.advance()

    def value(self) -> Formula:
        token = self.current
        self.advance()
        if token in ("-", "+"):
            out = self.value()
            return Formula(-out.top, out.bottom) if token == "-" else out
        if token == "(":
            val = self.expr(0)
            if self.current != ")":
                raise ValueError("Missing closing parenthesis")
            self.advance()
        elif token in self.variables:
            val = Formula(self.variables[token], RING.one)
        elif token and token[0] in "0123456789.":
            number = Q(token)
            if number > 100:
                raise ValueError("Excessive constant")
            val = Formula(RING(number), RING.one)
        else:
            raise ValueError("Invalid atom")
        if self.current == "**":
            self.advance()
            if self.current not in ("1", "2", "3", "4"):
                raise ValueError("Exponent outside 1 to 4")
            power = int(self.current)
            val = Formula(val.top**power, val.bottom**power)
            self.advance()
        return val


def parse(text: str, *, rate: bool) -> Formula:
    reader = Reader(text, rate)
    result = reader.expr(0)
    if reader.current:
        raise ValueError("Trailing input")
    return result


def separate(p: Formula, h: Formula) -> balance.Law | None:
    """Project onto axes, then check both polynomial identities globally."""
    f = p.fix((Z, 0), (G, 1))
    neg = p.fix((X, 0), (G, 1))
    readout = h.fix((X, 0))
    if not h.same(readout):
        return None
    if p.top * f.bottom * neg.bottom != p.bottom * (
        G * f.top * neg.bottom + neg.top * f.bottom
    ):
        return None
    return balance.Law(f.as_map(0), neg.as_map(1, -1), readout.as_map(1))


def contradiction(p: Formula, h: Formula) -> str | None:
    """One exact violation suffices, also when the formula does not separate."""
    if p.fix((X, 0), (Z, 0)).top or h.fix((X, 0), (Z, 0)).top:
        return "nonzero_rest"
    initial = p.fix((Z, 0))
    if h.fix((Z, 0)).top:
        return "onset_jump"
    if not initial.top:
        return "stationary_at_start"
    if h.top.diff(Z).subs(Z, 0):
        # The slope is a product of two nonzero polynomials over positive
        # denominators. It cannot vanish on an open set of (x,g).
        return "nonzero_initial_slope"
    if not h.same(h.fix((X, 0))):
        # Every positive step must depart z=0, otherwise this amplitude has
        # no response, contradicting strictly increasing positive effects.
        # Vary duration over a small open interval. Jump-free shutoff would
        # imply H(x,z)=H(0,z) there for every x, hence identically.
        return "shutoff_jump_or_no_response"
    h = h.fix((X, 0))
    if not h.top:
        return "no_output"
    if ar.leading(h.as_map(1).num) < 0:
        return "negative_output"
    for g in (1, 2, 4):
        rate = p.fix((G, g))
        if any(rate.top(x, 0, g) <= 0 for x in (1, 2, 4)):
            return "no_positive_start"
        if ar.leading(rate.fix((X, 0)).as_map(1).num) >= 0:
            return "no_decline_after_short_pulse"
    return None


def _split(poly: PolyElement):
    """Factor P into its three one-variable slices if their product is exact."""
    if not poly:
        return None
    sx = poly.subs(Z, 1).subs(G, 1)
    sz = poly.subs(X, 1).subs(G, 1)
    sg = poly.subs(X, 1).subs(Z, 1)
    if sx * sz * sg != poly * poly(1, 1, 1) ** 2:
        return None
    return sx, sz


def effective(p: Formula, h: Formula) -> balance.Law | None:
    """Additional shape check only, allowing a positive change in speed.

    If the positive and negative parts of the numerator each separate
    over x,z,g, then its sign is that of k(g) F(x) - B(z). The factors
    absorbed into speed and k must be strictly positive, even at rest.
    This preserves equilibrium and signs of boundary slopes. It does
    not preserve the dynamics or authorize a substitution in fitting.
    """
    if not h.same(h.fix((X, 0))):
        return None
    a, b = [
        _split(RING.from_dict({m: c * s for m, c in p.top.items() if c * s > 0}))
        for s in (1, -1)
    ]
    if a is None or b is None or not b[0](0, 0, 0) or not a[1](0, 0, 0):
        return None
    try:
        return balance.Law(
            Formula(a[0], b[0]).as_map(0),
            Formula(b[1], a[1]).as_map(1),
            h.fix((X, 0)).as_map(1),
        )
    except ValueError:
        return None


def small_step(p: Formula, h: Formula) -> tuple[int, int, int] | None:
    """Find a power law for the first positive equilibrium at gain one.

    At z=x**(p/r)*w all mixed terms must have strictly higher order
    than x**p. The limiting rate numerator after division by x**p
    is a - b*w**r with a,b positive. Its unique positive zero is
    simple. The first positive equilibrium therefore has this scaling.
    """
    u = p.fix((G, 1))
    a = u.fix((Z, 0)).as_map(0)
    b = u.fix((X, 0)).as_map(1, -1)
    if not h.same(h.fix((X, 0))) or any(
        ar.leading(v.num) <= 0 or v.num[0] for v in (a, b)
    ):
        return None
    obs = h.fix((X, 0)).as_map(1)
    if obs.num[0] or ar.leading(obs.num) <= 0:
        return None
    j, k = balance.order(a), balance.order(b)
    if any(i * k + m * j <= j * k for i, m, _ in u.top if i and m):
        return None
    return j, balance.order(obs), k


def _first_equilibrium(flow: ar.Poly) -> tuple[Q, Q] | None:
    """Enclose the first zero after a positive start, including touching roots.

    z=b*t/(1+t) maps t>0 onto (0,b). Sturm's rule on the transformed
    polynomial proves that no earlier root was skipped by the bisection.
    """
    if flow[0] <= 0:
        return None

    def before(b: Q) -> bool:
        row = ar.ONE
        poly = ar.ZERO
        for i in reversed(range(len(flow))):
            poly = ar.add((Q(0), *poly), ar.scale(row, flow[i] * b**i))
            row = ar.mul(row, (Q(1), Q(1)))
        return ar.positive(poly)

    low, high = Q(0), Q(1)
    for _ in range(18):
        if ar.horner(flow, high) == 0 and before(high):
            return high, high
        if not before(high):
            break
        low, high = high, 2 * high
    else:
        return None
    for _ in range(22):
        mid = (low + high) / 2
        if before(mid):
            if ar.horner(flow, mid) == 0:
                return mid, mid
            low = mid
        else:
            high = mid
    return low, high


def counterexample(p: Formula, h: Formula, *, exact: bool) -> dict | None:
    """Prove a violation at explicit amplitudes without a floating-point solve."""
    if not h.same(h.fix((X, 0))):
        return None
    obs = h.fix((X, 0)).as_map(1)
    try:
        obs.check()
    except ValueError:
        return None
    for gain in (1, 2, 4):
        for x in (Q(1), Q(1, 8), Q(8)):
            evidence = []
            for step in (x, 2 * x):
                flow = coeffs(p.fix((G, gain), (X, step)).top, 1)
                site = {"gain": gain, "step": str(step)}
                if flow[0] <= 0:
                    return site | {"reason": "no_positive_start"}
                if ar.positive(flow):
                    return site | {"reason": "no_finite_equilibrium"}
                if not (bounds := _first_equilibrium(flow)):
                    break
                # Recover an exact readout even at an irrational state when
                # N(z) - c D(z) vanishes modulo the rate numerator.
                n, d = (ar.divide(w, flow)[1] for w in (obs.num, obs.den))
                c = ar.leading(n) / ar.leading(d) if d != ar.ZERO else None
                if c is not None and ar.scale(d, c) == n:
                    evidence.append([c, c])
                else:
                    evidence.append([obs(v) for v in bounds])
            if len(evidence) == 2:
                (a, b), (c, d) = evidence
                if (
                    c > 2 * b
                    or (exact and d < 2 * a)
                    or (not exact and (c >= 2 * b or d <= a))
                ):
                    return {
                        "gain": gain,
                        "step": str(x),
                        "reason": "steady_doubling",
                        "first": [str(a), str(b)],
                        "second": [str(c), str(d)],
                    }
    return None
