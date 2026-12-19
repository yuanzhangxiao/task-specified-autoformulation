"""Linear constraints on a nonlinear model's responses across training events.

For each nonlinear subexpression relax its values to arbitrary constants
within classes of events with identical histories for that subexpression.
The remaining equations are affine in these unknowns. Each time has its
own linear space of possible forecasts, valid for every parameter vector.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.research.trajectory_function_fitting import _rows
from scripts.history_certificate import _scope, _Span
from scripts.specification_contrast import whiten


def _groups(text: str, params: set[str]) -> set[frozenset[str]]:
    """Return arguments that must be treated jointly, retaining additive splits."""

    def symbols(node):
        functions = {n.func for n in ast.walk(node) if isinstance(n, ast.Call)}
        return {
            n.id
            for n in ast.walk(node)
            if isinstance(n, ast.Name) and n not in functions
        } - params

    def visit(node):
        if isinstance(node, (ast.Name, ast.Constant)):
            return set()
        if isinstance(node, ast.UnaryOp):
            return visit(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return visit(node.left) | visit(node.right)
            if isinstance(node.op, (ast.Mult, ast.Div)) and not symbols(node.right):
                return visit(node.left)
            if isinstance(node.op, ast.Mult) and not symbols(node.left):
                return visit(node.right)
        # A call's function identifier is not an input.
        args = node.args if isinstance(node, ast.Call) else [node]
        names = set().union(*(symbols(a) for a in args))
        return {frozenset(names)} if names else set()

    return visit(RestrictedParser().parse(text, location="response").tree.body)


def _dependencies(spec: dict, target: str) -> tuple:
    graph, f = spec["graph"], spec["formula"]
    edges, rules = graph["sources"], graph["initializers"]
    params = set(f["parameters"])
    groups = set()
    for name in _ancestors(target, edges)[0]:
        if name in f["initializers"]:
            for names in _groups(f["initializers"][name], params):
                groups.add((tuple(sorted(names)), ()))
        for names in _groups(f["equations"][name], params):
            initial, forcing = set(), set()
            for symbol in names:
                if symbol not in edges:
                    forcing.add(symbol)
                    continue
                states, drivers = _ancestors(symbol, edges)
                forcing.update(drivers)
                for k in states & rules.keys():
                    r = rules[k]
                    if r["mode"] == "observed_initial":
                        initial.add(r["channel"])
                    else:
                        initial.update(r.get("public_initials", []))
            groups.add((tuple(sorted(initial)), tuple(sorted(forcing))))
    return tuple(sorted(groups))


def _projector(space: _Span, n: int) -> np.ndarray:
    """Form an orthogonal complement after exact integer rank determination."""
    if len(space.basis) == n:
        return np.zeros((n, n))
    p = np.eye(n)
    for v, norm in space.basis:
        a = max(map(abs, v))
        q = np.array([i / a for i in v])
        p -= np.outer(q, q) * (a * a / norm)
    return p


@lru_cache(maxsize=96)
def _spaces(initials: tuple, signals: tuple, groups: tuple, size: int) -> np.ndarray:
    """Expand the space monotonically, so innovations lie in the current space."""
    n = len(initials)
    out = np.zeros((size - 1, n, n))
    space = _Span(n)
    for col in zip(*initials, strict=True):
        space.add(col)
    labels = [list(a) for a, _ in groups]
    previous, rank = None, -1
    for i in range(size):
        if len(space.basis) == n:
            break
        for s in signals:
            space.add([r[i] for r in s])
        for j, (_, series) in enumerate(groups):
            partition = {}
            for k in range(n):
                key = (labels[j][k], *(s[k][i] for s in series))
                partition.setdefault(key, []).append(k)
            for index, ids in enumerate(partition.values()):
                for k in ids:
                    labels[j][k] = index
                if index:
                    space.add([int(k in ids) for k in range(n)])
        if i:
            if rank != len(space.basis):
                previous, rank = _projector(space, n), len(space.basis)
            out[i - 1] = previous
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class Block:
    """One target on a shared grid, fitting events before assessment events."""

    time: tuple
    y: np.ndarray
    p: np.ndarray
    n_fit: int


def prepare(
    spec: dict, rows: list[dict], scales: dict, *, n_fit: int = 0
) -> list[Block]:
    """Use only complete training trajectories and a predetermined split."""
    train = _rows(rows, "train")
    if type(n_fit) is not int or not 0 <= n_fit < len(train):
        raise ValueError("Invalid fitting subset")
    ordered = sorted(enumerate(train), key=lambda item: item[1].time)
    out = []
    for target, initial, drivers, _ in _scope(spec, train, scales):
        groups = _dependencies(spec, target)
        for t, batch in groupby(ordered, key=lambda item: item[1].time):
            idx, events = zip(*batch, strict=True)
            a = sum(k < n_fit for k in idx)
            if len(idx) == a or len(idx) == 1:
                continue
            data = [
                r.inputs
                | r.auxiliaries
                | r.targets
                | {"t": t}
                | {k: (v,) * len(t) for k, v in r.covariates.items()}
                for r in events
            ]

            def starts(keys, data=data):
                return tuple(tuple(d[k][0] for k in keys) for d in data)

            def series(keys, data=data):
                return tuple(tuple(d[k] for d in data) for k in keys)

            p = _spaces(
                starts(initial),
                series(drivers),
                tuple((starts(i), series(s)) for i, s in groups),
                len(t),
            )
            if p.any():
                y = np.array([r.targets[target][1:] for r in events]).T / scales[target]
                out.append(Block(t, y, p, a))
    return out


def _innovations(block: Block, length: float) -> np.ndarray:
    return whiten(
        block.time[1:], block.y, 1.0, length * (block.time[-1] - block.time[0])
    )


def _transpose(block: Block, w: np.ndarray, length: float) -> np.ndarray:
    """Apply the transpose of the unit-SD innovation transform."""
    if not length:
        return w
    dt = np.diff(block.time[1:])[:, None] / (length * (block.time[-1] - block.time[0]))
    result = w.copy()
    result[1:] /= np.sqrt(-np.expm1(-2 * dt))
    result[:-1] -= np.exp(-dt) * result[1:]
    return result


def _dot(p, y):
    return np.einsum("tij,tj->ti", p, y)


def independent(
    blocks: list[Block], pairs: int, *, length: float = 0.0, assessment: bool = False
) -> float:
    """Bound fitting NMSE or unit-SD assessment SSE without a fitting cap."""
    if pairs < 1 or not np.isfinite(length) or length < 0:
        raise ValueError("Invalid objective")
    total = 0.0
    for block in blocks:
        if block.n_fit:
            raise ValueError("Cannot use fitting events in assessment loss")
        observed = _innovations(block, length) if assessment else block.y
        norm = np.linalg.norm(_dot(block.p, observed))
        lower = max(0.0, norm - 1e-10 * (1 + np.linalg.norm(observed))) ** 2
        total += lower if assessment else lower / (pairs * len(observed))
    return float(total)


def linked(blocks: list[Block], fit_pairs: int, start: float, length: float) -> float:
    """Bound assessment SSE given that the *same* model cannot worsen on A.

    In standardized innovations at unit SD, w is orthogonal to every possible
    forecast. The A part of w dotted with the residual cannot exceed the
    known fitting budget times the dual norm. B must pay for the rest.
    Every weight choice gives a valid inequality. The finite list affects
    tightness only. No fitted or recovered B prediction is used here.
    """
    if (
        fit_pairs < 1
        or not np.isfinite([start, length]).all()
        or min(start, length) < 0
    ):
        raise ValueError("Invalid recovery budget or error law")
    penalties = np.array([0.0, 1.0, 15.0, 255.0, 4095.0])
    totals = np.zeros((4, len(penalties)))
    for block in blocks:
        p, a = block.p, block.n_fit
        z = _innovations(block, length)
        r = _dot(p, z)
        gram = p[:, :, :a] @ p[:, :, :a].transpose(0, 2, 1)
        for j, eta in enumerate(penalties):
            # Penalize directions that can be explained by moving fit outputs.
            sol = np.linalg.solve(np.eye(p.shape[-1]) + eta * gram, r[..., None])[
                ..., 0
            ]
            w = _dot(p, sol)
            wa = _transpose(block, w[:, :a], length)
            totals[:, j] += [
                np.sum(w * z),
                fit_pairs * len(z) * np.sum(wa**2),
                np.sum(w[:, a:] ** 2),
                np.linalg.norm(sol) * (1 + np.linalg.norm(z)),
            ]
    dot, cost, norm2, size = totals
    useful = np.maximum(0, dot - np.sqrt(start * cost) - 1e-9 * (1 + size))
    result = np.divide(useful**2, norm2, out=np.zeros_like(norm2), where=norm2 > 1e-16)
    return float(np.max(result))
