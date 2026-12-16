"""Exact, training-only gain reductions for the staged recovery search."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.staged_fit_search import Search


def _constant_forcings(engine: Search) -> dict[str, float]:
    """Equal knots guarantee equal values at every linear interpolation stage."""
    if not engine.rows or any(
        not r.trajectory_id.startswith("train_") for r in engine.rows
    ):
        raise ValueError("Expected training trajectories only")
    channels = [r.inputs | r.auxiliaries for r in engine.rows]
    constants = {}
    for name in engine.model.forcings:
        if name == "t" or any(name not in c for c in channels):
            continue
        level = channels[0][name][0]
        if all(v == level for c in channels for v in c[name]):
            constants[name] = level
    return constants


def _literal(node: ast.expr) -> float | None:
    """Read a signed numeric literal from the restricted grammar."""
    sign = 1
    if isinstance(node, ast.UnaryOp):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    return sign * float(node.value) if isinstance(node, ast.Constant) else None


def _zero_channel(node: ast.expr, constants: dict[str, float]) -> str | None:
    """Recognize a supplied zero or exactly centered channel, optionally scaled."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        if _literal(node.right) in (None, 0):
            return None
        node = node.left
    center = 0.0
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        center = _literal(node.right)
        node = node.left
    if (
        isinstance(node, ast.Name)
        and center is not None
        and constants.get(node.id) == center
    ):
        return node.id
    return None


def inactive(engine: Search) -> dict[str, str]:
    """Certify only gains whose every use directly multiplies a zero forcing.

    Initializer uses always disqualify a gain. The proof applies to this training
    subset only, so keep the original equations and values for prediction.
    """
    constants = _constant_forcings(engine)
    parser = RestrictedParser()
    uses: Counter[str] = Counter()
    proofs: dict[str, list[str]] = defaultdict(list)
    for field in ("initializers", "equations"):
        for name, text in engine.formula[field].items():
            tree = parser.parse(text, location=f"{field}.{name}").tree
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    uses[node.id] += 1
                if (
                    field != "equations"
                    or not isinstance(node, ast.BinOp)
                    or not isinstance(node.op, ast.Mult)
                ):
                    continue
                for gain, factor in ((node.left, node.right), (node.right, node.left)):
                    if not isinstance(gain, ast.Name) or gain.id not in engine.keys:
                        continue
                    if (source := _zero_channel(factor, constants)) is not None:
                        proofs[gain.id].append(
                            f"{name}: {ast.unparse(factor)} is zero because "
                            f"{source} = {constants[source]!r} at every training knot"
                        )
    return {
        gain: " | ".join(sorted(set(items)))
        for gain, items in sorted(proofs.items())
        if len(items) == uses[gain]
    }
