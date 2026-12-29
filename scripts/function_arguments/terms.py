"""Validate a proposed scalar operation and bind it to two bounded coordinates."""

from __future__ import annotations

import re
from functools import lru_cache

import casadi as ca
import numpy as np

from scripts.coupled_revision import operators
from scripts.open_expansion import formula
from scripts.shape_arguments import export, operations, screen

_ALLOWED = set(operators._DIRECT) | set(operators._BINARY) | {"X", "number", "C"}


def normalize(text: str) -> str:
    """Read a unary expression in T, with at most one optional scalar C."""
    if type(text) is not str or not 1 <= len(text) <= formula.LIMIT:
        raise ValueError("Expected a bounded operation string")
    return _normalized(text)


@lru_cache(maxsize=512)
def _normalized(text: str) -> str:
    body = text.strip()
    bare = re.fullmatch(r"([a-z][a-z0-9]*)\s*(?:\(\s*\))?", body)
    if bare and formula.ALIASES.get(bare[1], bare[1]) in formula.UNARY:
        body = f"{bare[1]}(T)"
    # Validate before removing whitespace. For instance, never join two literals.
    body = operations.normalize(body)
    body = re.sub(
        r"\b[a-z][a-z0-9]*\b", lambda m: formula.ALIASES.get(m[0], m[0]), body
    )
    body = (
        "".join(body.split())
        .replace("^", "**")
        .replace("\u2212", "-")
        .replace("\u00d7", "*")
    )
    shape = formula.compile_form(operations.bind(body, "X"))
    if not shape.tree.names() <= _ALLOWED:
        raise ValueError("No bounded symbolic implementation")
    return body


def array(values) -> np.ndarray:
    """Accept only finite real arrays, without string or complex coercion."""
    a = np.asarray(values)
    if a.dtype.kind not in "iuf":
        raise ValueError("Expected real values")
    with np.errstate(over="ignore"):
        a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite values")
    return a


def coordinate(values) -> np.ndarray:
    """Inputs must already be dimensionless and bounded at deployment."""
    a = array(values)
    if not a.size or np.any(np.abs(a) > 1):
        raise ValueError("Expected coordinates inside [-1, 1]")
    return a


def _regular_hypot(node: formula.Node, env: dict) -> None:
    """CasADi's derivative of hypot at a double zero is undefined."""
    if node.op == "hypot":
        a, b = (operators._box(arg, env) for arg in node.args)
        if a.low <= 0 <= a.high and b.low <= 0 <= b.high:
            raise ValueError("Possible zero norm")
    for arg in node.args:
        _regular_hypot(arg, env)


def checked(op: str, template: str, settings: tuple[float, ...]):
    """Apply the coupled solver's domain checks on the entire driver box."""
    shape, center = operators.checked(op, template, settings)
    if "hypot" in op:
        env = {k: export.Bound(k, -1, 1) for k in ("X", "Y")}
        env.update(
            (k, export._constant(v))
            for k, v in zip(shape.parameters, settings, strict=True)
        )
        _regular_hypot(shape.tree, env)
    return shape, center


def _term(term: dict) -> tuple[str, str, tuple[float, ...]]:
    """Validate the JSON types before cache lookup, including bool versus int."""
    if type(term) is not dict or set(term) != {"operation", "template", "settings"}:
        raise ValueError("Expected operation, template and settings only")
    op, template, values = (
        normalize(term["operation"]),
        term["template"],
        term["settings"],
    )
    if type(template) is not str or template not in screen.TEMPLATES:
        raise ValueError("Unknown argument template")
    if (
        type(values) is not list
        or not 1 <= len(values) <= 3
        or any(type(v) not in (int, float) or not abs(v) <= 8 for v in values)
    ):
        raise ValueError("Invalid operation settings")
    return op, template, tuple(map(float, values))


def numerical(term: dict, x, y):
    """Evaluate F(T) - F(0) using the independently implemented numerical tree."""
    op, template, settings = _term(term)
    shape, center = checked(op, template, settings)
    u, v = np.broadcast_arrays(coordinate(x), coordinate(y))
    return shape.values(u, v, settings) - center


def _symbol(node: formula.Node, env: dict):
    """Retain the coupled implementation except for sinc near its removable pole."""
    if "sinc" not in node.names():
        return operators._symbol(node, env)
    if node.op == "pow":
        return _symbol(node.args[0], env) ** float(node.args[1].read(env))
    args = [_symbol(a, env) for a in node.args]
    if node.op == "sinc":
        # Differentiating sin(v)/v can overflow for tiny nonzero v. The first
        # omitted term in the small branch has magnitude below 1e-24 / 9!.
        v = args[0]
        small = ca.fabs(v) < 1e-3
        u = ca.if_else(small, 1, v)
        w = v * v
        series = 1 + w * (-1 / 6 + w * (1 / 120 - w / 5040))
        return ca.if_else(small, series, ca.sin(u) / u)
    return (operators._DIRECT if len(args) == 1 else operators._BINARY)[node.op](*args)


@lru_cache(maxsize=256)
def _function(op: str, template: str, settings: tuple[float, ...]) -> ca.Function:
    """Build once as SX so literals and functions also compose with MX callers."""
    shape, center = checked(op, template, settings)
    x, y = ca.SX.sym("x"), ca.SX.sym("y")
    env = dict(zip(shape.parameters, settings, strict=True)) | {"X": x, "Y": y}
    return ca.Function("correction", [x, y], [_symbol(shape.tree, env) - center])


def symbolic(term: dict, x, y):
    """Return a centered CasADi scalar. Symbolic inputs require a bounded caller."""
    for value in (x, y):
        if isinstance(value, ca.SX | ca.MX | ca.DM):
            if not value.is_scalar():
                raise ValueError("Expected scalar coordinates")
            if not value.is_constant():
                continue
            value = float(value)
        if coordinate(value).ndim:
            raise ValueError("Expected bounded scalar coordinates")
    return _function(*_term(term))(x, y)
