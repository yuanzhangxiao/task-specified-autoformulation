"""Optional notation layer. Normalization can never add a mathematical operation."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .formula import (
    BINARY,
    LIMIT,
    MAX_DEPTH,
    MAX_NODES,
    PARAMETERS,
    UNARY,
    compile_form,
)

IDENT = r"[A-Za-z][A-Za-z_0-9]{0,23}"
EQUATION = re.compile(
    rf"({IDENT})\s*\(\s*({IDENT}(?:\s*,\s*{IDENT})?)\s*\)\s*=\s*([^;]+)"
)
VARIABLE = re.compile(r"^[A-Z]$")


@dataclass(frozen=True)
class Reading:
    text: str
    mode: str


def _parse(text: str) -> ast.expr:
    try:
        expr = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid formula") from exc
    if len(list(ast.walk(expr))) > 3 * MAX_NODES:
        raise ValueError("Oversize syntax tree")
    return expr


def _function(text: str) -> str:
    """Apply one explicit binding without nested definitions or arbitrary code."""
    fragments = text.split(";")
    if len(fragments) > 2:
        raise ValueError("Only one function definition")
    m = EQUATION.fullmatch(fragments[0].strip())
    if not m:
        return text
    name, signature, rhs = m.groups()
    params = [v.strip() for v in signature.split(",")]
    if (
        name in UNARY
        or name in BINARY
        or name in params
        or len(set(params)) != len(params)
        or set(params).intersection({*PARAMETERS, "pi", "e"})
    ):
        raise ValueError("Ambiguous local binding")
    body = _parse(rhs)
    found = {n.id for n in ast.walk(body) if isinstance(n, ast.Name)}
    if name in found:
        raise ValueError("Recursive or ambiguous local name")
    if len(fragments) == 1:
        if (set(params) - {"X", "Y"}) & found:
            raise ValueError("Missing binding for a local argument")
        return rhs
    tail = fragments[1].strip()
    if len(params) == 1 and re.fullmatch(rf"{params[0]}\s*=\s*[^;=]+", tail):
        tail = name + "(" + tail.split("=", 1)[1] + ")"
    tree = _parse(tail)
    calls = 0
    budget = MAX_NODES

    def rewrite(node, depth=0, bindings=None):
        nonlocal calls, budget
        budget -= 1
        if budget < 0 or depth > MAX_DEPTH:
            raise ValueError("Excessive expansion")
        if isinstance(node, ast.Name):
            if bindings is not None and node.id in bindings:
                return bindings[node.id]
            return node.id
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            if abs(node.value) > 1e12:
                raise ValueError("Huge constant")
            return repr(node.value)
        if isinstance(node, ast.BinOp):
            ops = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.Div: "/",
                ast.Pow: "**",
            }
            if type(node.op) in ops:
                a = rewrite(node.left, depth + 1, bindings)
                b = rewrite(node.right, depth + 1, bindings)
                return f"({a}{ops[type(node.op)]}{b})"
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            return "(" + sign + rewrite(node.operand, depth + 1, bindings) + ")"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            if node.func.id == name:
                if bindings is not None or len(node.args) != len(params):
                    raise ValueError("Invalid local application")
                calls += 1
                args = {}
                for k, v in zip(params, node.args, strict=True):
                    if k not in found and (not isinstance(v, ast.Name) or v.id != k):
                        raise ValueError("Unused argument supplied")
                    if any(
                        isinstance(a, ast.Call)
                        and isinstance(a.func, ast.Name)
                        and a.func.id == name
                        for a in ast.walk(v)
                    ):
                        raise ValueError("Nested application")
                    args[k] = rewrite(v, depth + 1)
                return rewrite(body, depth + 1, args)
            args = ",".join(rewrite(x, depth + 1, bindings) for x in node.args)
            return node.func.id + "(" + args + ")"
        raise ValueError("Unexpected syntax")

    result = rewrite(tree)
    if not calls:
        raise ValueError("Missing application")
    return result


def read(text: str, *, free_capitals: bool = False) -> Reading:
    """Preserve all accepted expressions. Foreign parameters require explicit opt-in."""
    try:
        compile_form(text)
        return Reading(text, "original")
    except ValueError:
        pass
    if not (isinstance(text, str) and 0 < len(text) <= LIMIT and text.isascii()) or any(
        c in text for c in "#\\\0"
    ):
        raise ValueError("Expected a bounded expression")
    expr = _function(text.replace("^", "**").strip()).strip()
    try:
        compile_form(expr)
        return Reading(expr, "definition")
    except ValueError:
        if not free_capitals:
            raise
    tree = _parse(expr)
    names = {
        v.id
        for v in ast.walk(tree)
        if isinstance(v, ast.Name) and VARIABLE.fullmatch(v.id)
    }
    names -= {"X", "Y"}
    extra = sorted(names - set(PARAMETERS))
    if not extra or len(names) > len(PARAMETERS):
        raise ValueError("Undefined parameters")
    vacant = [k for k in PARAMETERS if k not in names]
    mapping = dict(zip(extra, vacant[: len(extra)], strict=True))
    renamed = re.sub(r"\b[A-Z]\b", lambda m: mapping.get(m[0], m[0]), expr)
    compile_form(renamed)
    return Reading(renamed, "coefficient_assumption")
