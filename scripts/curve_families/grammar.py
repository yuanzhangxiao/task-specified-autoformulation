"""Read a small mathematical language. No generated text is executed."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass

from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.expressions.parser import RestrictedParser

# Each placeholder is a bounded, dimensionless coordinate. The algorithm
# binds it to a state, auxiliary or control currently used in the equation.
UNARY = ("tanh", "sin", "sigmoid", "exp")
SLOTS = ("first", "second", "third")
SCALES = (1, 3)
PARSER = RestrictedParser(max_length=96, max_nodes=45, max_depth=11)
SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "string"} for k in SLOTS},
    "required": list(SLOTS),
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Value:
    """Safe expression, interval enclosure, and value at the origin."""

    text: str
    low: float
    high: float
    zero: float


def _node(node: ast.AST, bindings: dict[str, str], scale: int) -> Value:
    if isinstance(node, ast.Name) and node.id in ("X", "Y") and node.id in bindings:
        return Value(bindings[node.id], -scale, scale, 0)
    if (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and 1 <= node.value <= 3
    ):
        return Value(str(node.value), node.value, node.value, node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        a = _build(node.operand, bindings, scale)
        return Value(f"(-{a.text})", -a.high, -a.low, -a.zero)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in UNARY
    ):
        a = _build(node.args[0], bindings, scale)
        name = node.func.id
        text = f"{name}({a.text})"
        if name == "sin":
            return Value(text, -1, 1, math.sin(a.zero))
        if name == "sigmoid" and (a.low < -64 or a.high > 64):
            raise ValueError("Sigmoid outside safe range")
        if name == "exp" and (a.low < -64 or a.high > 8):
            raise ValueError("Exponential outside safe range")
        fn = {
            "tanh": math.tanh,
            "exp": math.exp,
            "sigmoid": lambda v: (math.tanh(v / 2) + 1) / 2,
        }[name]
        return Value(text, fn(a.low), fn(a.high), fn(a.zero))
    if isinstance(node, ast.BinOp):
        a = _build(node.left, bindings, scale)
        if isinstance(node.op, ast.Pow):
            if (
                not isinstance(node.right, ast.Constant)
                or type(node.right.value) is not int
                or node.right.value not in (2, 3)
            ):
                raise ValueError("Only square and cube allowed")
            n = node.right.value
            vals = [a.low**n, a.high**n]
            if a.low <= 0 <= a.high:
                vals.append(0.0)
            return Value(f"({a.text}**{n})", min(vals), max(vals), a.zero**n)
        b = _build(node.right, bindings, scale)
        if isinstance(node.op, ast.Add):
            left, right = sorted([a.text, b.text])
            return Value(
                f"({left}+{right})", a.low + b.low, a.high + b.high, a.zero + b.zero
            )
        if isinstance(node.op, ast.Sub):
            return Value(
                f"({a.text}-{b.text})", a.low - b.high, a.high - b.low, a.zero - b.zero
            )
        if isinstance(node.op, ast.Div):
            if b.low < 0.001:
                raise ValueError("Denominator not bounded away from zero")
            text = f"({a.text}/{b.text})"
            b = Value("", 1 / b.high, 1 / b.low, 1 / b.zero)
        elif isinstance(node.op, ast.Mult):
            left, right = sorted([a.text, b.text])
            text = f"({left}*{right})"
        else:
            raise ValueError("Unsupported binary operation")
        prod = [x * y for x in (a.low, a.high) for y in (b.low, b.high)]
        return Value(text, min(prod), max(prod), a.zero * b.zero)
    raise ValueError("Only dimensionless X, optional Y and approved operators allowed")


def _build(node: ast.AST, bindings: dict[str, str], scale: int) -> Value:
    try:
        value = _node(node, bindings, scale)
    except ArithmeticError as exc:
        raise ValueError("Unstable family") from exc
    if not all(
        math.isfinite(x) and abs(x) <= 1e4 for x in (value.low, value.high, value.zero)
    ):
        raise ValueError("Unsafe family range")
    return value


def compile_shape(text: str) -> ast.AST:
    """Bound numbers, depth and argument count before binding any symbols."""
    if (
        not isinstance(text, str)
        or len(text) > 96
        or not re.fullmatch(r"[XYa-z1-3 ()*/+\-]+", text)
    ):
        raise ValueError("Invalid family syntax")
    if set(re.findall(r"[A-Za-z]+", text)) - {"X", "Y", *UNARY}:
        raise ValueError("Undeclared family symbol")
    try:
        parsed = PARSER.parse(text.strip(), location="family")
    except (ModelValidationError, RecursionError) as exc:
        raise ValueError("Invalid family syntax") from exc
    if "X" not in parsed.symbols or parsed.symbols - {"X", "Y"}:
        raise ValueError("Expected X and optionally Y")
    node = parsed.tree.body
    count = sum(
        isinstance(v, (ast.BinOp, ast.UnaryOp, ast.Call)) for v in ast.walk(node)
    )
    if count > 8:
        raise ValueError("More than eight operations")
    _build(node, {"X": "X", "Y": "Y"}, 1)
    return node


def bind(node: ast.AST, scale: int, x: str, y: str = "") -> str:
    """Render centered expressions from trusted coordinate substitutions only."""
    if scale not in SCALES:
        raise ValueError("Unapproved argument scale")
    mapping = {n: f"({scale}*{a})" for n, a in (("X", x), ("Y", y)) if a}
    a = _build(node, mapping, scale)
    return a.text if a.zero == 0 else f"({a.text}-({a.zero}))"


def read(response: dict) -> tuple[list[str], dict]:
    """Retain valid slots and record duplicate or rejected slots individually."""
    if type(response) is not dict or set(response) != set(SLOTS):
        raise ValueError("Wrong proposal fields")
    log = {}
    accepted = []
    seen = set()
    for key in SLOTS:
        try:
            text = response[key]
            node = compile_shape(text)
            label = bind(node, 1, "X", "Y")
            if label in seen:
                raise ValueError("Repeated family")
            accepted.append(text.strip())
            seen.add(label)
            log[key] = "valid"
        except ValueError as exc:
            log[key] = str(exc)
    return accepted, log
