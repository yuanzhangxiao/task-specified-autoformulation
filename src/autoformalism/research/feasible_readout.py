"""Fit an isolated affine readout subject to factual and intervention floors."""

from __future__ import annotations

import ast

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.research.staged_fit_search import Search


class _ArrayOps:
    """Elementwise equivalents for the existing restricted expression walker."""

    if_else = staticmethod(np.where)
    fabs = staticmethod(np.fabs)
    fmin = staticmethod(np.fmin)
    fmax = staticmethod(np.fmax)
    sin = staticmethod(np.sin)
    exp = staticmethod(np.exp)
    log = staticmethod(np.log)
    tanh = staticmethod(np.tanh)
    sqrt = staticmethod(np.sqrt)
    power = staticmethod(np.power)


def _affine(node: ast.AST, keys: set[str], kinds: dict[str, bool]) -> bool:
    """Prove affine dependence, recording coefficients used only as abs(name)."""
    if isinstance(node, ast.Constant):
        return False
    if isinstance(node, ast.Name):
        if node.id not in keys:
            return False
        if kinds.setdefault(node.id, False):
            raise ValueError("Cannot mix signed and magnitude coordinates")
        return True
    if isinstance(node, ast.Call):
        arg = node.args[0]
        if node.func.id == "abs" and isinstance(arg, ast.Name) and arg.id in keys:
            if not kinds.setdefault(arg.id, True):
                raise ValueError("Cannot mix signed and magnitude coordinates")
            return True
        if any(_affine(a, keys, kinds) for a in node.args):
            raise ValueError("Nonlinear readout coefficient")
        return False
    if isinstance(node, ast.UnaryOp):
        return _affine(node.operand, keys, kinds)
    if isinstance(node, ast.BinOp):
        a = _affine(node.left, keys, kinds)
        b = _affine(node.right, keys, kinds)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return a or b
        if isinstance(node.op, ast.Mult) and not (a and b):
            return a or b
        if isinstance(node.op, ast.Div) and not b:
            return a
        if a or b:
            raise ValueError("Nonlinear readout coefficient")
        return False
    raise ValueError("Unsupported affine syntax")


def _solve(a: np.ndarray, y: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Minimize ||a x - y|| subject to c x >= d. Require a KKT certificate."""
    if not all(np.isfinite(z).all() for z in (a, y, c, d)):
        raise ArithmeticError("Nonfinite readout data")
    q, r = np.linalg.qr(a, mode="reduced")
    if len(y) < a.shape[1] or not np.linalg.cond(r) < 1e9:
        raise ArithmeticError("Unresolved readout rank")
    center = np.linalg.solve(r, q.T @ y)
    # In coordinates v = R (x - center) the objective is Euclidean distance.
    h = c @ np.linalg.inv(r)
    gap = d - c @ center
    scale = np.maximum(np.linalg.norm(h, axis=1), 1e-12)
    h /= scale[:, None]
    gap /= scale
    v = np.zeros_like(center)
    active = []
    for _ in range(4 * len(v) + 8):
        slack = h @ v - gap
        j = int(np.argmin(slack))
        if slack[j] >= -1e-9:
            x = center + np.linalg.solve(r, v)
            if not np.isfinite(x).all() or np.min(c @ x - d) < -1e-8:
                raise ArithmeticError("Readout projection lost feasibility")
            return x
        if j in active:
            break
        active.append(j)
        while active:
            rows = h[active]
            v, _, rank, _ = np.linalg.lstsq(rows, gap[active], rcond=1e-9)
            if rank != len(active):
                raise ArithmeticError("Unresolved active constraints")
            multipliers = np.linalg.lstsq(rows.T, v, rcond=1e-9)[0]
            if multipliers.min() < 0:
                active.pop(int(multipliers.argmin()))
                continue
            if np.max(np.abs(v - rows.T @ multipliers)) > 1e-8:
                raise ArithmeticError("Unresolved readout stationarity")
            if np.max(np.abs(rows @ v - gap[active])) > 1e-8:
                raise ArithmeticError("Inconsistent active readout constraints")
            break
        else:
            v.fill(0)
    raise ArithmeticError("Readout active set did not converge")


class Readout:
    """Reuse integrated states to profile one algebraic target with no consumers."""

    def __init__(self, engine: Search, target: str, records: list):
        g, f = engine.graph, engine.formula
        if (
            target not in engine.names
            or g["variable_types"][target] != "algebraic"
            or any(target in sources for sources in g["sources"].values())
        ):
            raise ValueError("Expected a downstream-free algebraic target")
        parser = RestrictedParser()
        self.expr = parser.parse(f["equations"][target], location=target)
        keys = self.expr.symbols & set(engine.keys)
        if not keys or keys.intersection(
            engine.spec.get("revision", {}).get("free", [])
        ):
            raise ValueError("Expected exclusive non-revision readout coefficients")
        others = [(k, v) for k, v in f["equations"].items() if k != target]
        for k, text in others + list(f["initializers"].items()):
            if keys & parser.parse(text, location=k).symbols:
                raise ValueError("Shared readout coefficient")
        kinds = {}
        _affine(self.expr.tree.body, keys, kinds)
        self.keys = sorted(keys)
        self.indices = [engine.keys.index(k) for k in self.keys]
        if kinds.keys() != keys or not np.all(engine.free[self.indices]):
            raise ValueError("Expected free affine readout coordinates")
        self.positive = [i for i, k in enumerate(self.keys) if kinds[k]]
        self.states = engine.model.states
        if len(records) < len(engine.records) or any(
            not np.array_equal(a, b)
            for (_, old), (_, new) in zip(engine.records, records, strict=False)
            for a, b in zip(old, new, strict=True)
        ):
            raise ValueError("Expected fitting records first")
        forcing = np.concatenate([args[1] for _, args in records], axis=1)
        self.public = dict(zip(engine.model.forcings, forcing, strict=True))
        if self.expr.symbols - keys - set(self.states) - self.public.keys():
            raise ValueError("Other algebraic sources are unsupported")
        self.target = engine.names.index(target)
        self.obs = engine.obs[self.target]
        self.lengths = [args[1].shape[1] for _, args in records]
        self.stats = {"attempts": 0, "failures": 0}

    def _design(self, values: list) -> tuple[np.ndarray, np.ndarray]:
        states = np.concatenate([x for _, x in values], axis=1)
        env = self.public | dict(zip(self.states, states, strict=True))
        env.update(dict.fromkeys(self.keys, 0.0))
        base = np.broadcast_to(_translate(_ArrayOps, self.expr, env), states.shape[1])
        columns = []
        for key in self.keys:
            columns.append(_translate(_ArrayOps, self.expr, env | {key: 1.0}) - base)
        return base, np.column_stack(columns)

    def project(
        self, values: list, x: np.ndarray, weight: np.ndarray, floor: np.ndarray
    ) -> None:
        """Only recorded rows contribute errors. All rows constrain the readout."""
        n = len(self.obs)
        if (
            weight.shape != (n,)
            or floor.shape != (sum(self.lengths),)
            or [y.shape[1] for y, _ in values] != self.lengths
        ):
            raise ValueError("Readout rows differ from the fitting design")
        self.stats["attempts"] += 1
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                base, design = self._design(values)
                c = np.vstack([design, np.eye(len(self.keys))[self.positive]])
                d = np.concatenate([floor - base, np.zeros(len(self.positive))])
                z = _solve(
                    design[:n] * weight[:, None], (self.obs - base[:n]) * weight, c, d
                )
                z[self.positive] = np.maximum(z[self.positive], 0.0)
                pred = base + design @ z
                if np.min(pred - floor) < -1e-8:
                    raise ArithmeticError("Readout restoration lost feasibility")
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            self.stats["failures"] += 1
            raise ArithmeticError("Unresolved conditional readout") from exc
        x[self.indices] = z
        start = 0
        for y, _ in values:
            end = start + y.shape[1]
            y[self.target] = pred[start:end]
            start = end
