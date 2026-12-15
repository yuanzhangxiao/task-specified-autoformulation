"""Small monotone response grammar shared by algorithm and model proposals."""

from __future__ import annotations

import ast
import keyword
import re
from dataclasses import dataclass, field

import numpy as np

from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.expressions.parser import (
    APPROVED_FUNCTION_ARITY,
    ParsedExpression,
    RestrictedParser,
)
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.research.feasible_readout import _ArrayOps

FUNCTION_RULES = (
    "Return 1 to 3 distinct terms as strings. Use H in at least one term. "
    "Signals are normalized and nonnegative. Allowed forms are a signal, x*y, "
    "x**2, x/(1+y), log(1+x), tanh(x), and compositions of these forms. "
    "Here x and y denote expressions. No H anywhere in a denominator. "
    "Use explicit *, parentheses, and no other numbers, sums, coefficients or "
    "functions. Each term may contain at most 4 signal occurrences after "
    "expanding squares, 2 nested functions and 128 characters."
)
_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{0,63}")
_LAG = "H"


def _identifier(text: str) -> bool:
    return (
        isinstance(text, str)
        and bool(_NAME.fullmatch(text))
        and not keyword.iskeyword(text)
        and text not in APPROVED_FUNCTION_ARITY
    )


def _parse(text: str) -> ast.expr:
    """No comments, Unicode name aliases, escapes, attributes or unbounded trees."""
    if (
        not isinstance(text, str)
        or len(text) > 128
        or not re.fullmatch(r"[a-zA-Z0-9_ *+()/\t]+", text)
    ):
        raise ValueError("Invalid term text")
    text = text.strip()
    try:
        node = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Invalid term syntax") from exc
    for part in ast.walk(node):
        if isinstance(part, ast.Constant) and text[
            part.col_offset : part.end_col_offset
        ] not in ("1", "2"):
            raise ValueError("Only literal 1 and 2 are allowed")
    return node


def _one_plus(node: ast.expr) -> ast.expr:
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Add)
        and isinstance(node.left, ast.Constant)
        and node.left.value == 1
    ):
        return node.right
    raise ValueError("Expected 1+x in denominator or log")


@dataclass(frozen=True)
class _Product:
    """Collect product factors and unit-shifted divisors without distributing sums."""

    numerators: tuple[str, ...]
    divisors: tuple[str, ...] = ()
    leaves: int = 1

    def text(self) -> str:
        return "*".join(sorted(self.numerators)) + "".join(
            f"/(1+{x})" for x in sorted(self.divisors)
        )


def _compile(node: ast.expr, allowed: set[str], depth: int = 0) -> _Product:
    if depth > 2:
        raise ValueError("Excessive function nesting")
    if isinstance(node, ast.Name) and node.id in allowed:
        return _Product((node.id,))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("tanh", "log")
        and len(node.args) == 1
        and not node.keywords
    ):
        log = node.func.id == "log"
        arg = _one_plus(node.args[0]) if log else node.args[0]
        inner = _compile(arg, allowed, depth + 1)
        value = f"log(1+{inner.text()})" if log else f"tanh({inner.text()})"
        return _Product((value,), leaves=inner.leaves)
    if not isinstance(node, ast.BinOp):
        raise ValueError("Unknown signal or unsupported term")
    left = _compile(node.left, allowed, depth)
    if isinstance(node.op, ast.Div):
        right = _compile(_one_plus(node.right), allowed - {_LAG}, depth)
        right = _Product((), (right.text(),), right.leaves)
    elif isinstance(node.op, ast.Mult):
        right = _compile(node.right, allowed, depth)
    elif (
        isinstance(node.op, ast.Pow)
        and isinstance(node.right, ast.Constant)
        and node.right.value == 2
    ):
        right = left
    else:
        raise ValueError("Unsupported operator or power")
    if left.leaves + right.leaves > 4:
        raise ValueError("Too many signal occurrences")
    return _Product(
        left.numerators + right.numerators,
        left.divisors + right.divisors,
        left.leaves + right.leaves,
    )


def _binding(value: str) -> str:
    """Bind only an identifier or an identifier divided by a positive scale."""
    if _identifier(value):
        return value
    if not isinstance(value, str) or len(value) > 128:
        raise ValueError("Invalid signal binding")
    match = re.fullmatch(
        r"\(([a-zA-Z0-9_]+)/((?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)\)",
        value,
    )
    if match and _identifier(match[1]) and 1e-12 <= float(match[2]) <= 1e12:
        return value
    raise ValueError("Invalid normalized signal binding")


@dataclass(frozen=True)
class Atom:
    """One canonical gain column plus its matching compiled-equation expression."""

    key: str
    _expr: ParsedExpression = field(compare=False, repr=False)

    @property
    def symbols(self) -> frozenset[str]:
        return self._expr.symbols

    @property
    def uses_lag(self) -> bool:
        return _LAG in self.symbols

    def values(self, data: dict[str, np.ndarray]) -> np.ndarray:
        """Evaluate the normalized term with the fitting grammar's numeric walker."""
        env = {}
        for name in self.symbols:
            if name not in data:
                raise ValueError("Missing readout signal")
            x = np.asarray(data[name])
            if x.dtype.kind not in "iuf" or not np.isfinite(x).all() or np.any(x < 0):
                raise ValueError("Expected finite nonnegative signals")
            env[name] = x.astype(float, copy=False)
        if len({x.shape for x in env.values()}) != 1:
            raise ValueError("Misaligned readout signals")
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                result = _translate(_ArrayOps, self._expr, env)
        except FloatingPointError as exc:
            raise ValueError("Numeric error in term") from exc
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite readout term")
        return result

    def render(self, symbols: dict[str, str]) -> str:
        """Substitute complete tokens once, preserving operator precedence."""
        if not self.symbols <= symbols.keys():
            raise ValueError("Missing signal binding")
        bound = {k: _binding(symbols[k]) for k in self.symbols}
        return _NAME.sub(lambda m: bound.get(m[0], m[0]), self.key)


def compile_terms(terms: list[str], names: tuple[str, ...]) -> list[Atom]:
    """Validate a proposal and return its terms in canonical deterministic order."""
    if not isinstance(terms, list) or not 1 <= len(terms) <= 3:
        raise ValueError("Expected one to three terms")
    if (
        not isinstance(names, tuple)
        or not all(_identifier(k) for k in names)
        or len({_LAG, *names}) != len(names) + 1
    ):
        raise ValueError("Expected unique signal names excluding H")
    allowed = {_LAG, *names}
    atoms = []
    for term in terms:
        key = _compile(_parse(term), allowed).text()
        if len(key) > 128:
            raise ValueError("Excessive expanded term length")
        try:
            expr = RestrictedParser().parse(key, location="readout")
        except ModelValidationError as exc:
            raise ValueError("Invalid compiled readout term") from exc
        atoms.append(Atom(key, expr))
    if len(set(atoms)) != len(atoms) or not any(a.uses_lag for a in atoms):
        raise ValueError("Expected distinct terms including a delayed path")
    return sorted(atoms, key=lambda a: a.key)
