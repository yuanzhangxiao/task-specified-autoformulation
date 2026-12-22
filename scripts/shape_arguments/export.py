"""Translate numerical trees to bounded terms in the existing graph grammar."""

from __future__ import annotations

import math
from dataclasses import dataclass

from autoformalism.expressions.parser import RestrictedParser
from scripts.open_expansion import formula


@dataclass(frozen=True)
class Bound:
    """Conservative mathematical range for one subtree on bounded coordinates."""

    text: str
    low: float
    high: float

    def __post_init__(self):
        if not -1e6 <= self.low <= self.high <= 1e6 or len(self.text) > 4096:
            raise ValueError("Unbounded or oversized subexpression")


def _constant(x: float) -> Bound:
    return Bound(f"({float(x)!r})", x, x)


def _power(a: Bound, b: Bound) -> Bound:
    p = b.low
    if b.high != p or not -16 <= p <= 16:
        raise ValueError("Unsupported exponent")
    if p == 0:
        return _constant(1)
    if p < 0:
        return _binary("/", _constant(1), _power(a, _constant(-p)))
    if p == 1:
        return a
    if not float(p).is_integer():
        if a.low <= 1e-6:
            raise ValueError("Fractional power domain")
        if p == 0.5:
            return _unary("sqrt", a)
        return _unary("exp", _binary("*", b, _unary("log", a)))
    bounds = [a.low ** int(p), a.high ** int(p)]
    if a.low <= 0 <= a.high:
        bounds.append(0.0)
    return Bound(f"({a.text}**{int(p)})", min(bounds), max(bounds))


def _binary(op: str, a: Bound, b: Bound) -> Bound:
    if op == "pow":
        return _power(a, b)
    if op not in ("+", "-", "*", "/"):
        raise ValueError("Binary function outside ODE grammar")
    text = f"({a.text}{op}{b.text})"
    if op == "+":
        return Bound(text, a.low + b.low, a.high + b.high)
    if op == "-":
        return Bound(text, a.low - b.high, a.high - b.low)
    if op == "*" and a.text == b.text:
        return _power(a, _constant(2))
    if op == "/":
        if b.low <= 1e-6 and b.high >= -1e-6:
            raise ValueError("Possible denominator zero")
        b = Bound("", 1 / b.high, 1 / b.low)
    bounds = [x * y for x in (a.low, a.high) for y in (b.low, b.high)]
    return Bound(text, min(bounds), max(bounds))


def _unary(op: str, x: Bound) -> Bound:
    if op == "neg":
        return Bound(f"(-{x.text})", -x.high, -x.low)
    if op == "cos":
        return _unary("sin", _binary("+", x, _constant(math.pi / 2)))
    if op == "log1p":
        return _unary("log", _binary("+", x, _constant(1)))
    if op == "expm1":
        return _binary("-", _unary("exp", x), _constant(1))
    if op == "sin":
        return Bound(f"sin({x.text})", -1, 1)
    if op not in {"tanh", "sigmoid", "exp", "log", "softplus", "sqrt"}:
        raise ValueError("Operation outside protected ODE grammar")
    if (op in {"log", "sqrt"} and x.low <= 1e-6) or (op == "exp" and x.high > 8):
        raise ValueError("Unsafe domain for protected solver")
    if op in {"exp", "sigmoid"} and (x.low < -64 or x.high > 64):
        raise ValueError("Unsafe exponential range")
    fn = formula.UNARY[op]
    return Bound(f"{op}({x.text})", float(fn(x.low)), float(fn(x.high)))


def emit(text: str, params: list[float], pair: tuple[str, str], slots: dict) -> str:
    """Center at zero, bind driver names and require production grammar acceptance."""
    item = formula.compile_form(text)
    bindings = {k: _constant(v) for k, v in zip(item.parameters, params, strict=True)}
    for key, name in zip(("X", "Y"), pair, strict=True):
        slot = slots[name]
        c, s = slot["center"], slot["scale"]
        expected = f"tanh(({name}-({c!r}))/({s!r}))"
        if (
            not name.isidentifier()
            or s <= 0
            or not math.isfinite(c + s)
            or slot["text"] != expected
        ):
            raise ValueError("Unverified coordinate")
        bindings[key] = Bound(expected, -1.0, 1.0)

    def build(node: formula.Node) -> Bound:
        if node.value is not None:
            return _constant(node.value)
        if not node.args:
            return bindings[node.op]
        args = [build(child) for child in node.args]
        if len(args) == 1:
            return _unary(node.op, *args)
        return _binary(node.op, *args)

    term = build(item.tree)
    offset = float(item.values(0.0, 0.0, params))
    result = _binary("-", term, _constant(offset)).text if offset else term.text
    parsed = RestrictedParser().parse(result, location="proposed addition")
    if not parsed.symbols or not set(parsed.symbols) <= set(pair):
        raise ValueError("Unbound driver")
    return result
