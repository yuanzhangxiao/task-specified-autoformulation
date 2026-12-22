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


def _inverse_erf(x):
    """Refine the runtime's low precision seed where its inverse is conditioned."""
    y = ca.erfinv(x)
    for _ in range(2):
        y += (x - ca.erf(y)) * (math.sqrt(math.pi) / 2) * ca.exp(y * y)
    return y


def _bessel(x, order: int, sign: int):
    """Horner series, |x| <= 8. At k >= 32 the next ratio is at most 16/33²."""
    z = sign * x * x / 4
    current = 0.0
    for k in range(32, -1, -1):
        current = current * z + 1 / (math.factorial(k) * math.factorial(k + order))
    return current * x / 2 if order else current


def _integral_exp(x):
    """Integral of exp(t²) from zero to x. On |x| <= 3 use 55 terms."""
    current = 0.0
    for k in range(54, -1, -1):
        current = current * (x * x) + 1 / ((2 * k + 1) * math.factorial(k))
    return current * x


# Only functions with a closed, finite and checked range on the argument box.
_DIRECT = {
    "j0": lambda x: _bessel(x, 0, -1),
    "j1": lambda x: _bessel(x, 1, -1),
    "i0": lambda x: _bessel(x, 0, 1),
    "i1": lambda x: _bessel(x, 1, 1),
    "erfi": lambda x: _integral_exp(x) * (2 / math.sqrt(math.pi)),
    "dawsn": lambda x: ca.exp(-x * x) * _integral_exp(x),
    "erfcx": lambda x: ca.exp(x * x) * (1 - ca.erf(x)),
    "sin": ca.sin,
    "cos": ca.cos,
    "tan": ca.tan,
    "sinc": lambda x: ca.if_else(x == 0, 1.0, ca.sin(x) / x),
    "erfinv": _inverse_erf,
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
    "hypot": ca.hypot,
    "atan2": ca.atan2,
}


def _range(op: str, a: export.Bound) -> export.Bound:
    if op not in _DIRECT:
        raise ValueError("Not supported in the bounded graph")
    lower, h = a.low, a.high
    amplitude = max(abs(lower), abs(h))
    if op in ("erfcx", "erfi", "dawsn") and amplitude > 3:
        raise ValueError("Gaussian integral range")
    if op in ("j0", "j1", "i0", "i1"):
        if amplitude > 8:
            raise ValueError("Bessel series range")
        # Bound by the absolute term series, also for the oscillating sign.
        limit = float(formula.MATH["i" + op[-1]](amplitude)) + 1e-10
        return export.Bound(f"{op}({a.text})", -limit, limit)
    if op == "dawsn":
        return export.Bound(f"{op}({a.text})", -amplitude, amplitude)
    if op in ("sin", "cos", "sinc"):
        lo, hi = -1.0, 1.0
    else:
        if op == "tan" and max(abs(lower), abs(h)) >= math.pi / 2 - 1e-5:
            raise ValueError("Possible tangent pole")
        if op == "erfinv" and max(abs(lower), abs(h)) > 0.99:
            raise ValueError("Inverse erf boundary")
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
    if node.op in ("hypot", "atan2"):
        a, b = args
        text = f"{node.op}({a.text},{b.text})"
        if node.op == "hypot":
            return export.Bound(
                text,
                0,
                math.hypot(max(abs(a.low), abs(a.high)), max(abs(b.low), abs(b.high))),
            )
        if b.low <= 1e-6:
            raise ValueError("Require positive second coordinate")
        return export.Bound(text, -math.pi / 2, math.pi / 2)
    return export._binary(node.op, *args)


def _symbol(node: formula.Node, env: dict):
    if node.value is not None:
        return ca.SX(node.value)
    if not node.args:
        return env[node.op]
    if node.op == "pow":
        # Reuse exactly the exponent the checked tree evaluated. Even exp2(3)
        # and exp(3*log(2)) need not be identical in floating point.
        exponent = float(node.args[1].read(env))
        return _symbol(node.args[0], env) ** exponent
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
