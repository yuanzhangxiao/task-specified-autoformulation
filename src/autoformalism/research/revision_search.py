"""Joint rollout fitting of revised equations with optional matched-response loss."""

from __future__ import annotations

import ast

import numpy as np
from scipy.optimize import least_squares

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import common_input_revision as common
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research.staged_fit_search import Search, weights
from autoformalism.research.trajectory_function_fitting import _residual

POLICIES = ("pooled", "constrained", "protected")
PAIR_WEIGHT = 0.10
PEAK_SHARE = 0.20
MARGIN_SD = 0.001


def _slope(node: ast.AST, key: str) -> float | None:
    """Prove an additive coefficient using only literal multipliers."""
    if not any(isinstance(n, ast.Name) and n.id == key for n in ast.walk(node)):
        return 0.0
    if isinstance(node, ast.Name):
        return 1.0
    if isinstance(node, ast.UnaryOp):
        v = _slope(node.operand, key)
        return -v if isinstance(node.op, ast.USub) and v is not None else v
    if isinstance(node, ast.BinOp):
        a, b = node.left, node.right
        if isinstance(node.op, (ast.Add, ast.Sub)):
            x, y = _slope(a, key), _slope(b, key)
            if x is not None and y is not None:
                return x + y if isinstance(node.op, ast.Add) else x - y
        if isinstance(node.op, ast.Mult):
            for literal, term in ((a, b), (b, a)):
                if isinstance(literal, ast.Constant):
                    z = _slope(term, key)
                    return None if z is None else literal.value * z
    return None


def intercept(spec: dict, target: str) -> tuple[str, float] | None:
    """Only profile an exclusive, downstream-free algebraic output intercept."""
    g, f = spec["graph"], spec["formula"]
    if g["variable_types"][target] != "algebraic" or any(
        target in sources for sources in g["sources"].values()
    ):
        return None
    parser = RestrictedParser()
    excluded = set(spec["revision"]["free"])
    for name, expr in f["initializers"].items():
        excluded.update(parser.parse(expr, location=name).symbols)
    for name, expr in f["equations"].items():
        if name != target:
            excluded.update(parser.parse(expr, location=name).symbols)
    tree = parser.parse(f["equations"][target], location=target).tree
    for key in sorted(f["parameters"].keys() - excluded):
        v = _slope(tree.body, key)
        if v and np.isfinite(v):
            return key, float(v)
    return None


class ResponseObjective:
    """Weighted whole curves plus equal contributions per matched input pair."""

    def __init__(self, engine: Search, request: dict):
        self.engine = engine
        revision = engine.spec["revision"]
        self.pooled = weights(engine.rows, engine.names, [], [])
        self.channel = engine.names.index(request["target"])
        pairs = common.schedule_pairs(engine.train, request["driver"])
        if (
            not pairs
            or pairs != request["pairs"]
            or any(request[k] != revision[k] for k in ("driver", "target"))
        ):
            raise ValueError("Mismatched intervention request")
        windows = {}
        cursor = 0
        for row in engine.rows:
            windows[row.trajectory_id] = cursor
            cursor += len(row.time)
        self.pairs = []
        y = engine.obs[self.channel] / engine.scale[self.channel]
        for p in pairs:
            start = p["start"]
            n = next(len(r.time) for r in engine.rows if r.trajectory_id == p["on"])
            on, off = (
                slice(windows[k] + start, windows[k] + n) for k in (p["on"], p["off"])
            )
            signal = y[on] - y[off]
            peak = int(np.argmax(abs(signal)))
            rms = float(np.mean(signal**2) ** 0.5)
            if rms <= edits.POLICY["signal_floor_sd"]:
                raise ValueError("Unresolved pair contrast")
            share = PAIR_WEIGHT * engine.obs.size / len(pairs)
            shape = np.sqrt(share * (1 - PEAK_SHARE) / len(signal)) / rms
            top = np.sqrt(share * PEAK_SHARE) / abs(signal[peak])
            self.pairs.append((on, off, peak, shape, top))
        self.size = engine.obs.size + sum(
            on.stop - on.start + 1 for on, *_ in self.pairs
        )
        self.adjust = []
        for k, aux in engine.spec["evidence"].get("offsets", {}).items():
            proof = intercept(engine.spec, k)
            if proof and k != request["target"]:
                name, slope = proof
                j = engine.names.index(k)
                floor = np.maximum(
                    0, np.concatenate([r.auxiliaries[aux] for r in engine.rows])
                )
                self.adjust.append((j, engine.keys.index(name), slope, floor))
        self.low = np.full(len(engine.keys), -np.inf)
        self.high = -self.low
        if revision["form"] in ("filtered", "both"):
            rate = engine.keys.index(revision["free"][0])
            dt = max(np.max(np.diff(r.time)) for r in engine.rows)
            span = np.median([r.time[-1] - r.time[0] for r in engine.rows])
            if dt <= 0 or span <= dt:
                raise ValueError("Insufficient time range for the filter")
            self.low[rate], self.high[rate] = -np.log(span), -np.log(dt)

    def project(self, values: list, x: np.ndarray) -> None:
        """Minimize pooled error over each intercept under all sampled lower bounds."""
        e = self.engine
        for j, index, slope, floor in self.adjust:
            y = np.concatenate([v[j] for v, _ in values])
            shift = np.average(e.obs[j] - y, weights=self.pooled[j] ** 2)
            shift = max(shift, np.max(floor - y) + MARGIN_SD * e.scale[j])
            x[index] += shift / slope
            for v, _ in values:
                v[j] += shift

    def residual(self, errors: np.ndarray, protect: bool) -> np.ndarray:
        """Errors are predicted minus observed, divided by fitting-only scales."""
        pieces = [(errors * self.pooled).ravel()]
        if protect:
            for on, off, peak, shape, top in self.pairs:
                diff = errors[self.channel, on] - errors[self.channel, off]
                pieces.extend((shape * diff, [top * diff[peak]]))
        return np.concatenate(pieces)

    def loss(self, curves: list[dict], protect: bool) -> float:
        """Score the original equations at the saved vector on the finer grid."""
        e = self.engine
        pred = np.concatenate(
            [np.array([c["predicted"][k] for k in e.names]) for c in curves], axis=1
        )
        err = self.residual((pred - e.obs) / e.scale[:, None], protect)
        return float(err @ err / e.obs.size)

    def allowed_rate(self, params: dict) -> bool:
        x = self.engine.vector(params)
        return bool(np.all(x >= self.low) and np.all(x <= self.high))


def _bounded(obj: ResponseObjective, initial, protect: bool, limit: int) -> dict:
    """Search in remaining coordinates, restoring the original vector for replay."""
    e = obj.engine
    active = e.free.copy()
    for _, index, _, _ in obj.adjust:
        active[index] = False
    lo, hi = obj.low[active], obj.high[active]
    calls = failures = 0
    best, loss = None, np.inf
    # Save projected coordinates for the exact terminal point without another fit.
    projection = {}

    def residual(free):
        nonlocal calls, failures, best, loss
        if calls >= limit:
            raise TimeoutError
        calls += 1
        x = initial.copy()
        x[active] = free
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                values = e.model.run(e.records, x)
                obj.project(values, x)
                r = obj.residual(_residual(values, e.obs, e.scale), protect)
                score = float(r @ r / e.obs.size)
                if not np.isfinite(score) or not np.isfinite(x).all():
                    raise ArithmeticError
        except ArithmeticError:
            failures += 1
            return np.full(obj.size if protect else e.obs.size, 1.0e10)
        projection[free.tobytes()] = x
        if score < loss and e._admissible(values):
            best, loss = x, score
        return r

    terminal = None
    try:
        result = least_squares(
            residual,
            np.clip(initial[active], lo, hi),
            bounds=(lo, hi),
            x_scale=e.units[active],
        )
        stop = result.message if result.success else "solver_limit"
        if result.success:
            terminal = projection.get(result.x.tobytes())
            if terminal is None:
                stop = "numerical_failure"
    except TimeoutError:
        stop = "budget"
    except (ArithmeticError, np.linalg.LinAlgError):
        stop = "numerical_failure"
    record = {
        "calls": calls,
        "failures": failures,
        "stop": stop,
        "terminal_matches": False,
    }
    if terminal is not None:
        endpoint = {"parameters": dict(zip(e.keys, terminal.tolist(), strict=True))}
        verified = e.replay(endpoint)
        record["terminal"] = endpoint
        if best is not None and verified is not None:
            delta = abs(terminal - best) / np.maximum(abs(best), e.units)
            record["terminal_matches"] = bool(np.all(delta <= 1e-6))
    if best is None:
        return record | {"parameters": None}
    return record | {
        "parameters": dict(zip(e.keys, best.tolist(), strict=True)),
        "objective": loss,
    }


def search(obj: ResponseObjective, policy: str, calls: int) -> list[dict]:
    """Matched two-start searches with a 60/40 checkpoint and restart."""
    if policy not in POLICIES or type(calls) is not int or calls < 2:
        raise ValueError("Invalid refit policy or allowance")
    e = obj.engine
    attempts = []
    for initial in e.starts:
        checkpoints = []
        prefix = 3 * calls // 5
        for limit in (prefix, calls - prefix):
            if policy == "pooled":
                shot = e.search(initial, obj.pooled, limit)
            else:
                shot = _bounded(obj, initial, policy == "protected", limit)
            if shot["parameters"] is not None:
                initial = e.vector(shot["parameters"])
            checkpoints.append(shot)
        attempts.append(checkpoints)
    return attempts
