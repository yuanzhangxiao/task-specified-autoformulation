"""Safe bounded operations for a continuously simulated graph.

The input is the restricted numerical tree. No expression text is executable.
An operation can be valid for scoring at samples and unsafe on the full box.
"""

from __future__ import annotations

import math
from functools import lru_cache

import casadi as ca
import numpy as np

from scripts.open_expansion import formula
from scripts.shape_arguments import export, operations, screen

# Only functions with a closed, finite and checked range on the argument box.
_DIRECT = {
    "sin": ca.sin,
    "cos": ca.cos,
    "tanh": ca.tanh,
    "atan": ca.atan,
    "asinh": ca.asinh,
    "sinh": ca.sinh,
    "cosh": ca.cosh,
    "exp": ca.exp,
    "expm1": ca.expm1,
    "log": ca.log,
    "log1p": ca.log1p,
    "sqrt": ca.sqrt,
    "abs": ca.fabs,
    "erf": ca.erf,
    "erfc": lambda a: 1 - ca.erf(a),
    "ndtr": lambda a: (1 + ca.erf(a / math.sqrt(2))) / 2,
    "sech": lambda a: 1 / ca.cosh(a),
    "sigmoid": lambda a: 1 / (1 + ca.exp(-a)),
    "softplus": lambda a: ca.log1p(ca.exp(a)),
    "neg": lambda a: -a,
    "exp2": lambda a: ca.exp(math.log(2) * a),
    "log2": lambda a: ca.log(a) / math.log(2),
    "log10": lambda a: ca.log(a) / math.log(10),
    "atanh": ca.atanh,
    "asin": ca.asin,
    "acos": ca.acos,
    "acosh": ca.acosh,
}

_BINARY = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "pow": lambda a, b: a**b,
}


def _range(op: str, a: export.Bound) -> export.Bound:
    if op not in _DIRECT:
        raise ValueError("Not supported in the bounded graph")
    lower, h = a.low, a.high
    if op in ("sin", "cos"):
        lo, hi = -1.0, 1.0
    else:
        if op in (
            "exp",
            "exp2",
            "expm1",
            "sinh",
            "cosh",
            "sech",
            "softplus",
            "sigmoid",
        ) and (lower < -64 or h > 64):
            raise ValueError("Exponential range")
        if op in ("sqrt", "log", "log2", "log10") and lower <= 1e-6:
            raise ValueError("Positive argument required")
        if op in ("atanh", "asin", "acos") and max(abs(lower), abs(h)) >= 1 - 1e-6:
            raise ValueError("Inverse function boundary")
        if (op == "acosh" and lower <= 1 + 1e-6) or (
            op == "log1p" and lower <= -1 + 1e-6
        ):
            raise ValueError("Function boundary")
        ends = [lower, h] + ([0.0] if lower < 0 < h else [])
        with np.errstate(all="ignore"):
            values = formula.MATH[op](np.asarray(ends))
        lo, hi = float(np.min(values)), float(np.max(values))
    return export.Bound(f"{op}({a.text})", lo, hi)


def _box(node: formula.Node, env: dict):
    if node.value is not None:
        return export._constant(node.value)
    if not node.args:
        return env[node.op]
    args = [_box(k, env) for k in node.args]
    if len(args) == 1:
        return _range(node.op, args[0])
    if node.op not in _BINARY:
        raise ValueError("Unrecognized binary operator")
    if node.op == "pow" and node.args[1].names() & {"X", "Y"}:
        raise ValueError("Need fixed exponent")
    return export._binary(node.op, *args)


def _symbol(node: formula.Node, env: dict):
    if node.value is not None:
        return node.value
    if not node.args:
        return env[node.op]
    args = [_symbol(k, env) for k in node.args]
    return (_DIRECT if len(args) == 1 else _BINARY)[node.op](*args)


@lru_cache(maxsize=8192)
def checked(operation: str, template: str, values: tuple[float, ...]):
    """Verify syntax and a conservative interval for every intermediate."""
    if template not in screen.TEMPLATES or not all(
        math.isfinite(v) and abs(v) <= 8 for v in values
    ):
        raise ValueError("Invalid argument setting")
    shape = formula.compile_form(operations.bind(operation, template))
    env = {"X": export.Bound("X", -1.0, 1.0), "Y": export.Bound("Y", -1.0, 1.0)}
    env.update(
        {k: export._constant(v) for k, v in zip(shape.parameters, values, strict=True)}
    )
    _box(shape.tree, env)
    center = float(shape.values(0.0, 0.0, values))
    if not math.isfinite(center):
        raise ValueError("Not defined at the origin")
    return shape, center


def symbolic(term: dict, x, y):
    """Build a centered correction from the identical verified tree."""
    values = tuple(term["settings"])
    shape, center = checked(term["operation"], term["template"], values)
    env = dict(zip(shape.parameters, values, strict=True)) | {"X": x, "Y": y}
    return _symbol(shape.tree, env) - center


def numerical(term: dict, x, y):
    """Independent NumPy/SciPy path for checking centered terms."""
    values = tuple(term["settings"])
    shape, center = checked(term["operation"], term["template"], values)
    return shape.values(x, y, values) - center
