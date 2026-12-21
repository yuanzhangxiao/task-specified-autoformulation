"""Parse mathematical proposals into a bounded, non-executable expression tree.

The transport accepts arbitrary strings. Names which have no reviewed
numeric meaning remain proposals and cannot become executable code.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import special

PARAMETERS = ("A", "B", "C")
LIMIT = 512
MAX_NODES = 128
MAX_DEPTH = 24
MAX_VALUE = 1e12

# Only these fixed callables can run. No object or module lookup from text.
UNARY = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "asinh": np.arcsinh,
    "acosh": np.arccosh,
    "atanh": np.arctanh,
    "exp": np.exp,
    "expm1": np.expm1,
    "exp2": np.exp2,
    "log": np.log,
    "log1p": np.log1p,
    "log2": np.log2,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "cbrt": np.cbrt,
    "abs": np.abs,
    "sigmoid": special.expit,
    "softplus": lambda x: np.logaddexp(x, 0.0),
    "erf": special.erf,
    "erfc": special.erfc,
    "erfi": special.erfi,
    "erfinv": special.erfinv,
    "erfcx": special.erfcx,
    "j0": special.j0,
    "j1": special.j1,
    "i0": special.i0,
    "i1": special.i1,
    "dawsn": special.dawsn,
    "ndtr": special.ndtr,
    "gammaln": special.gammaln,
    "gamma": special.gamma,
    "digamma": special.digamma,
    "sech": lambda x: 1 / np.cosh(x),
    "sinc": lambda x: np.sinc(x / np.pi),
}
BINARY = {"pow": np.power, "atan2": np.arctan2, "hypot": np.hypot}
ALIASES = {
    "arctan": "atan",
    "arcsin": "asin",
    "arccos": "acos",
    "arctan2": "atan2",
    "arcsinh": "asinh",
    "arccosh": "acosh",
    "arctanh": "atanh",
    "ln": "log",
    "logistic": "sigmoid",
    "expit": "sigmoid",
    "power": "pow",
}
OPS = {ast.Add: "+", ast.Mult: "*", ast.Div: "/", ast.Sub: "-", ast.Pow: "pow"}
MATH = {
    **UNARY,
    **BINARY,
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": np.divide,
    "neg": np.negative,
}
CONSTANTS = {"pi": math.pi, "e": math.e}
LOCAL = re.compile(r"f\s*\(\s*T\s*\)\s*=\s*([^;]+);\s*([^;]+)")


class Unsupported(ValueError):
    """The proposer supplied an unimplemented mathematical operation."""


class DomainError(ValueError):
    """An evaluated node left the finite real computation domain."""


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple[Node, ...] = ()
    value: float | None = None

    def read(self, env: dict) -> np.ndarray | np.float64:
        if self.value is not None:
            return np.float64(self.value)
        if not self.args:
            return env[self.op]
        result = MATH[self.op](*(a.read(env) for a in self.args))
        # Test intermediates, too. Saturation must never hide an invalid input.
        if not np.max(np.abs(result)) <= MAX_VALUE:
            raise DomainError("Nonfinite or excessive intermediate")
        return result

    def names(self) -> set[str]:
        return {self.op}.union(*(a.names() for a in self.args))


@dataclass(frozen=True)
class Shape:
    text: str
    tree: Node
    parameters: tuple[str, ...]

    def values(self, x, y, theta=()):
        args = dict(zip(self.parameters, np.asarray(theta, dtype=float), strict=True))
        if not all(np.ndim(v) == 0 and abs(v) <= MAX_VALUE for v in args.values()):
            raise DomainError("Invalid parameter")
        with np.errstate(all="ignore"):
            return self.tree.read(
                {"X": np.asarray(x, float), "Y": np.asarray(y, float), **args}
            )

    def old_operations(self) -> bool:
        """Operations-only control, keeping free coefficients and numeric literals."""
        allowed = {
            "X",
            "Y",
            *PARAMETERS,
            "number",
            "neg",
            "+",
            "-",
            "*",
            "/",
            "sin",
            "tanh",
            "sigmoid",
            "exp",
        }

        def old(n: Node):
            return (
                n.op in allowed or (n.op == "pow" and n.args[1].value in (2, 3))
            ) and all(old(v) for v in n.args)

        return old(self.tree)


def _parse(text: str):
    try:
        return ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, OverflowError) as error:
        raise ValueError("Expected one mathematical expression") from error


@lru_cache(maxsize=1024)
def compile_form(text: str) -> Shape:
    """Support optional f(T)=...; ... by hygienic, budgeted substitution."""
    if not isinstance(text, str) or not 1 <= len(text) <= LIMIT:
        raise ValueError("Invalid mathematical text length")
    clean = (
        text.replace("\u2212", "-")
        .replace("\u00d7", "*")
        .replace("π", "pi")
        .replace("^", "**")
        .strip()
    )
    if not clean.isascii() or any(s in clean for s in ("#", "\\", "\x00")):
        raise ValueError("Non-mathematical token")
    local = LOCAL.fullmatch(clean)
    definition = _parse(local[1]) if local else None
    if definition is not None and not any(
        isinstance(n, ast.Name) and n.id == "T" for n in ast.walk(definition)
    ):
        raise ValueError("Unused local argument")
    formula = _parse(local[2] if local else clean)
    remaining = MAX_NODES
    uses = 0

    def read(a, depth=0, arg=None, *, inside=False):
        nonlocal remaining, uses
        remaining -= 1
        if depth > MAX_DEPTH or remaining < 0:
            raise ValueError("Expanded expression too complex")

        def child(v):
            return read(v, depth + 1, arg, inside=inside)

        if isinstance(a, ast.Name):
            key = a.id
            if key in CONSTANTS:
                return Node("number", value=CONSTANTS[key])
            if key in PARAMETERS or (not inside and key in ("X", "Y")):
                return Node(key)
            if inside and key == "T":
                return read(arg, depth + 1)
            raise ValueError("Unbound name")
        if isinstance(a, ast.Constant) and type(a.value) in (float, int):
            if not abs(a.value) <= MAX_VALUE:
                raise ValueError("Numeric literal out of range")
            return Node("number", value=float(a.value))
        if isinstance(a, ast.UnaryOp):
            if isinstance(a.op, ast.UAdd):
                return child(a.operand)
            if isinstance(a.op, ast.USub):
                return Node("neg", (child(a.operand),))
        if isinstance(a, ast.BinOp) and type(a.op) in OPS:
            return Node(OPS[type(a.op)], (child(a.left), child(a.right)))
        if isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and not a.keywords:
            name = a.func.id
            if (
                name == "f"
                and definition is not None
                and not inside
                and len(a.args) == 1
            ):
                uses += 1
                return read(definition, depth + 1, a.args[0], inside=True)
            name = ALIASES.get(name, name)
            if name not in UNARY and name not in BINARY:
                raise Unsupported("Unregistered function")
            if len(a.args) != (2 if name in BINARY else 1):
                raise ValueError("Wrong function arity")
            return Node(name, tuple(map(child, a.args)))
        raise ValueError("Unsupported mathematical syntax")

    tree = read(formula)
    names = tree.names()
    if not names.intersection({"X", "Y"}) or (local and not uses):
        raise ValueError("Missing input or unused local function")
    return Shape(text, tree, tuple(p for p in PARAMETERS if p in names))
