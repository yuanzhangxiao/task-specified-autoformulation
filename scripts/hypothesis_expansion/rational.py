"""A small exact grammar for nonnegative magnitudes. Never run submitted text.

Coefficients are stored in increasing degree. Check division at every syntax
node *before* cancellation. This rejects holes such as v/v at the origin.
"""

from __future__ import annotations

import functools
import itertools
import re
from dataclasses import dataclass
from fractions import Fraction as Q

Poly = tuple[Q, ...]
ZERO = (Q(0),)
ONE = (Q(1),)
X = (Q(0), Q(1))
LIMIT = 8
TOKEN = re.compile(r"(?:[0-9]{1,3}(?:\.[0-9]{1,4})?|\.[0-9]{1,4}|v|\*\*|[+*/()-])")


def trim(coefs) -> Poly:
    p = list(coefs)
    while p and not p[-1]:
        p.pop()
    return tuple(p) or ZERO


def scale(a: Poly, k: Q) -> Poly:
    return trim(k * c for c in a)


def add(a: Poly, b: Poly) -> Poly:
    p = list(a) + [Q(0)] * max(0, len(b) - len(a))
    for j, x in enumerate(b):
        p[j] += x
    return trim(p)


def mul(a: Poly, b: Poly) -> Poly:
    if a == ZERO or b == ZERO:
        return ZERO
    p = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    p[i + j] += x * y
    return trim(p)


def derivative(p: Poly) -> Poly:
    return trim(i * x for i, x in enumerate(p) if i)


def twice(p: Poly) -> Poly:
    return tuple(x * 2**i for i, x in enumerate(p))


def divide(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if b == ZERO:
        raise ValueError("Zero polynomial divisor")
    d = [Q(0)] * max(0, len(a) - len(b) + 1)
    while len(a) >= len(b) and a != ZERO:
        j = len(a) - len(b)
        d[j] = a[-1] / b[-1]
        a = add(a, (Q(0),) * j + scale(b, -d[j]))
    return trim(d), a


def leading(a: Poly) -> Q:
    """First nonzero coefficient at the origin."""
    return next((v for v in a if v), Q(0))


def _changes(row: list) -> int:
    return sum(x * y < 0 for x, y in itertools.pairwise(row))


@functools.lru_cache(maxsize=1024)
def positive(p: Poly) -> bool:
    """Strict positivity on (0, infinity) by Sturm's rule, including double roots."""
    if leading(p) <= 0 or p[-1] <= 0:
        return False
    if min(p) >= 0:
        return True
    if len(p) > 2 * LIMIT + 1:
        raise ValueError("High-degree sign proof outside grammar")
    chain = [p, derivative(p)]
    while True:
        residue = divide(*chain[-2:])[1]
        if residue == ZERO:
            break
        chain.append(scale(residue, -1 / abs(residue[-1])))
    return _changes([leading(v) for v in chain]) == _changes([v[-1] for v in chain])


def canonical(p: Poly, q: Poly) -> tuple[Poly, Poly]:
    """Reduce fractions and require a finite positive denominator on [0,infinity)."""
    if max(len(p), len(q)) > 2 * LIMIT + 1 or any(
        max(c.numerator.bit_length(), c.denominator.bit_length()) > 256 for c in p + q
    ):
        raise ValueError("Arithmetic budget exceeded")
    if not q[0]:
        raise ValueError("Division at zero")
    if q[0] < 0:
        p, q = scale(p, -1), scale(q, -1)
    if not positive(q):
        raise ValueError("Possible pole")
    a, b = p, q
    while b != ZERO:
        a, b = b, divide(a, b)[1]
    p, q = divide(p, a)[0], divide(q, a)[0]
    if max(len(p), len(q)) > LIMIT + 1:
        raise ValueError("Excess polynomial degree")
    return scale(p, 1 / q[0]), scale(q, 1 / q[0])


def horner(p: Poly, v):
    result = Q(0)
    for c in reversed(p):
        result = result * v + c
    return result


@dataclass(frozen=True)
class Map:
    num: Poly
    den: Poly = ONE

    @property
    def zero(self) -> bool:
        return self.num == ZERO

    def __call__(self, v: Q) -> Q:
        return horner(self.num, v) / horner(self.den, v)

    def check(self, *, speed=False, optional=False) -> None:
        if speed:
            if not positive(self.num):
                raise ValueError("Nonpositive speed")
        elif not (self.zero and optional):
            deriv = add(
                mul(derivative(self.num), self.den),
                scale(mul(self.num, derivative(self.den)), -1),
            )
            if self.num[0] or not positive(deriv):
                raise ValueError("Expected strictly increasing zero-based map")

    def op(self, right: Map, op: str) -> Map:
        p, q, r, s = self.num, self.den, right.num, right.den
        if op in ("+", "-"):
            n, d = add(mul(p, s), scale(mul(q, r), 1 if op == "+" else -1)), mul(q, s)
        elif op == "*":
            n, d = mul(p, r), mul(q, s)
        elif op == "/":
            n, d = mul(p, s), mul(q, r)
        else:
            raise ValueError("Invalid arithmetic operator")
        return Map(*canonical(n, d))


class Reader:
    """A bounded recursive descent parser with explicit powers only."""

    def __init__(self, text: str):
        if not isinstance(text, str) or not 1 <= len(text) <= 96 or not text.isascii():
            raise ValueError("Invalid formula size")
        fields = TOKEN.findall(text)
        if not 1 <= len(fields) <= 64 or "".join(fields) != text.replace(" ", ""):
            raise ValueError("Invalid token")
        self.tokens = iter(fields)
        self.advance()

    def advance(self) -> None:
        self.current = next(self.tokens, "")

    def value(self) -> Map:
        token = self.current
        self.advance()
        if token == "(":
            left = self.expr(0)
            if self.current != ")":
                raise ValueError("Missing closing parenthesis")
            self.advance()
        elif token == "v":
            left = Map(X)
        elif token and token[0] in "0123456789.":
            x = Q(token)
            if x > 100:
                raise ValueError("Excessive constant")
            left = Map((x,))
        else:
            raise ValueError("Expected argument, constant or group")
        if self.current == "**":
            self.advance()
            if self.current not in ("1", "2", "3", "4"):
                raise ValueError("Exponent outside 1 to 4")
            base = left
            for _ in range(int(self.current) - 1):
                left = left.op(base, "*")
            self.advance()
        return left

    def expr(self, precedence: int) -> Map:
        left = self.value()
        ops = {"+": 1, "-": 1, "*": 2, "/": 2}
        while ops.get(self.current, 0) > precedence:
            op = self.current
            self.advance()
            left = left.op(self.expr(ops[op]), op)
        return left


@functools.lru_cache(maxsize=1024)
def parse(text: str) -> Map:
    reader = Reader(text)
    expr = reader.expr(0)
    if reader.current:
        raise ValueError("Unexpected trailing input")
    return expr
