"""Search for a specified trajectory feature under per-event preservation limits.

The oracle evaluates the original restricted graph with every free coefficient,
including initialization and algebraic readout parameters. Files, task labels,
optimizer starts and decisions about construction belong to the caller.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import feature_sensitivity
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.staged_fit_search import Search

# Leave a little room for independent fine-grid replays at the public limits.
EVENT_FACTOR = POLICY["event_loss_factor"] - 0.001
MAX_ITER = 180


def _square(a: np.ndarray) -> np.ndarray:
    """Mean square of column zero and its derivatives in subsequent columns."""
    v = a.reshape(-1, a.shape[-1])
    result = (2 / len(v)) * (v[:, 0] @ v)
    result[0] *= 0.5
    return result


def _derivative(flow, ca):
    """Differentiate the complete physical rollout, including the initial map."""
    args = [ca.MX.sym(f"x{i}", *flow.size_in(i)) for i in range(flow.n_in())]
    y = flow(*args)[0]
    return ca.Function("feature_jac", args, [ca.jacobian(ca.vec(y), args[0])])


class FeatureSearch:
    """A linear feature operator acts on normalized target errors and tangents.

    The input axes are (target, concatenated sample, value plus tangents).
    The output axes are (feature, value plus tangents). Auxiliary schedules
    passed as extra rows contribute only domain constraints.
    """

    # Fraction of each squared contrast limit reserved for finer-grid replay.
    contrast_reserve = 0.0

    def __init__(
        self,
        engine: Search,
        parameters: dict,
        baseline: dict,
        features: Callable[[np.ndarray], np.ndarray],
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        extra=(),
        contrasts=(),
    ):
        e = self.e = engine
        self.fn = features
        self.active = np.flatnonzero(e.free)
        self.names = [e.keys[i] for i in self.active]
        self.origin = e.vector(parameters)
        self.units = np.maximum(abs(self.origin), np.maximum(0.1, e.units))[self.active]
        self.lo, self.hi = [self.encode(v) for v in (lower, upper)]
        ids = [r.trajectory_id for r in e.rows]
        if (
            set(parameters) != set(e.keys)
            or not self.names
            or not np.isfinite(self.origin).all()
            or not np.all(self.lo <= 1e-10)
            or not np.all(self.hi >= -1e-10)
            or not np.all(self.lo < self.hi)
            or not np.array_equal(self.origin[~e.free], e.start[~e.free])
            or set(ids) != set(baseline)
            or not all(0 <= v < np.inf for v in baseline.values())
        ):
            raise ValueError("Invalid training baseline or parameter domain")
        self.budgets = np.array([EVENT_FACTOR * baseline[k] + 1e-12 for k in ids])
        self.contrasts = tuple(contrasts)
        self.records = e.records + [e.model.record(r) for r in extra]
        self.slices = []
        self.floors = []
        self.derivatives = {}
        cursor = 0
        for i, (flow, args) in enumerate(self.records):
            n = args[-1].size + 1
            if n not in self.derivatives:
                self.derivatives[n] = _derivative(flow, e.model.ca)
            self.slices.append(slice(cursor, cursor + n))
            cursor += n
            floor = np.zeros((len(e.names), n))
            for j, name in enumerate(e.names):
                if e.contract["target_domains"][name] == "positive":
                    floor[j] = 1e-10 * e.scale[j]
                aux = e.spec["evidence"].get("offsets", {}).get(name)
                if aux:
                    # A small interior margin protects the finer replay.
                    floor[j] += 1e-5 * e.scale[j]
                if aux and i < len(e.rows):
                    floor[j] += np.maximum(0.0, e.rows[i].auxiliaries[aux])
            self.floors.append(floor)
        self.calls = self.jacobians = 0

    def encode(self, x):
        return (x[self.active] - self.origin[self.active]) / self.units

    def decode(self, z):
        x = self.origin.copy()
        x[self.active] += self.units * z
        return x

    def paired_guards(self, outputs: list[np.ndarray]) -> tuple[np.ndarray, ...]:
        """Constrain paired simulations before subtracting observed trajectories."""
        return ()

    def evaluate(self, z, derivatives=False):
        """Return predictions, feature residuals, objective and positive slacks."""
        e = self.e
        x = self.decode(z)
        self.calls += 1
        self.jacobians += int(derivatives)
        values = e.model.run(self.records, x)
        outputs, domains = [], []
        for i, ((_flow, args), (y, _)) in enumerate(
            zip(self.records, values, strict=True)
        ):
            a = y[:, :, None]
            if derivatives:
                # CasADi vec stacks targets within each sample.
                jac = np.asarray(self.derivatives[y.shape[1]](x, *args))
                jac = (jac[:, self.active] * self.units).reshape(y.shape[1], len(y), -1)
                a = np.concatenate((a, jac.swapaxes(0, 1)), axis=2)
            a = a / e.scale[:, None, None]
            slack = a[:, :, 0] - self.floors[i] / e.scale[:, None]
            # Enforce the minimum over every sample for each event and target.
            idx = np.argmin(slack, axis=1)
            rows = np.arange(len(y))
            domain = a[rows, idx].copy()
            domain[:, 0] = slack[rows, idx]
            domains.append(domain)
            outputs.append(a)
        paired = self.paired_guards(outputs)
        blocks = outputs[: len(e.rows)]
        for i, a in enumerate(blocks):
            a[:, :, 0] -= e.obs[:, self.slices[i]] / e.scale[:, None]
        errors = np.concatenate(blocks, axis=1)
        feature = self.fn(errors)
        if feature.shape != (len(feature), errors.shape[-1]) or not len(feature):
            raise ValueError("Invalid feature layout")
        event = np.stack([_square(b[:, 1:]) for b in blocks])
        budget = -event / self.budgets[:, None]
        budget[:, 0] += 1
        guards = [budget, *domains, *paired]
        for j, on, off, peak in self.contrasts:
            signal = (e.obs[j, on] - e.obs[j, off]) / e.scale[j]
            diff = errors[j, on] - errors[j, off]
            for v, limit in (
                (diff, POLICY["max_relative_rmse"] ** 2 * np.mean(signal**2)),
                (
                    diff[peak : peak + 1],
                    (POLICY["max_relative_peak_error"] * signal[peak]) ** 2,
                ),
            ):
                if not limit > 0:
                    raise ValueError("Degenerate input contrast")
                guard = -_square(v) / limit
                guard[0] += 1 - self.contrast_reserve
                guards.append(guard)
        matrix = np.vstack([_square(feature), *guards])
        if not (np.isfinite(matrix).all() and np.isfinite(errors).all()):
            raise ArithmeticError("Invalid feature rollout or derivatives")
        return errors, feature, matrix

    def screen(self):
        """Check analytic tangents on both sides before any attribution."""
        zero = np.zeros(len(self.names))
        errors, features, _ = self.evaluate(zero, True)
        unreliable, bounds = [], []
        for i, name in enumerate(self.names):
            if self.lo[i] > -1e-5 or self.hi[i] < 1e-5:
                bounds.append(name)
                continue
            try:
                for step in (1e-5, -1e-5, 5e-6, -5e-6):
                    d = zero.copy()
                    d[i] = step
                    changed = self.evaluate(d)
                    for base, value in zip(
                        (errors, features), changed[:2], strict=True
                    ):
                        jac = base[..., i + 1]
                        fd = (value[..., 0] - base[..., 0]) / step
                        if np.linalg.norm(fd - jac) > 0.01 * np.linalg.norm(jac) + 1e-7:
                            raise ArithmeticError("Unstable derivative")
            except ArithmeticError:
                unreliable.append(name)
        analysis = feature_sensitivity.diagnose(
            self.names,
            errors[..., 1:].reshape(-1, len(zero)),
            features[:, 1:],
            features[:, 0],
            unreliable=unreliable,
            at_bounds=bounds,
        )
        analysis["units"] = dict(zip(self.names, self.units.tolist(), strict=True))
        return analysis

    def solve(self, parameters: dict, *, limit=MAX_ITER) -> dict:
        """Retain the best feasible point even when a later SQP step fails."""
        if limit < 1:
            raise ValueError("Expected a positive iteration limit")
        start = self.encode(self.e.vector(parameters))
        before = self.calls, self.jacobians
        zero = np.zeros_like(start)
        base = self.evaluate(zero, True)[2]
        # Precondition constraint and objective gradients without changing the loss.
        scale = np.maximum(1, np.max(abs(base[:, 1:]), axis=0))
        best, saved, cache = np.inf, None, {}
        failed = 0

        def score(w, jac=False):
            nonlocal best, saved, failed
            if not np.array_equal(cache.get("w"), w):
                cache.clear()
                cache["w"] = w.copy()
            if "matrix" not in cache or (jac and cache["matrix"].shape[1] == 1):
                try:
                    with np.errstate(over="raise", divide="raise", invalid="raise"):
                        matrix = self.evaluate(w / scale, jac)[2]
                except ArithmeticError:
                    failed += 1
                    if jac:
                        raise
                    matrix = np.full((len(base), 1), -1e6)
                    matrix[0, 0] = 1e6
                if matrix[0, 0] < best and matrix[1:, 0].min() >= -1e-8:
                    best, saved = float(matrix[0, 0]), w.copy()
                cache["matrix"] = matrix
            return cache["matrix"]

        score(zero)
        terminal = None
        success = False
        try:
            result = minimize(
                lambda w: score(w)[0, 0],
                start * scale,
                method="SLSQP",
                jac=lambda w: score(w, True)[0, 1:] / scale,
                bounds=list(zip(self.lo * scale, self.hi * scale, strict=True)),
                constraints={
                    "type": "ineq",
                    "fun": lambda w: score(w)[1:, 0],
                    "jac": lambda w: score(w, True)[1:, 1:] / scale,
                },
                options={"maxiter": limit, "ftol": 1e-9},
            )
            terminal = result.x
            message, success = str(result.message), bool(result.success)
            # Prefer a converged tie over an arbitrary intermediate iterate.
            end = score(terminal)[:, 0]
            if success and end[0] <= best + 1e-9 and end[1:].min() >= -1e-8:
                best, saved = float(end[0]), terminal.copy()
        except ArithmeticError:
            message = "unresolved derivatives"

        def params(point):
            if point is None:
                return None
            return dict(
                zip(self.e.keys, self.decode(point / scale).tolist(), strict=True)
            )

        return {
            "parameters": params(saved),
            "terminal": params(terminal),
            "feature_mse": best if saved is not None else None,
            "stop": message,
            "success": success,
            "failures": failed,
            "calls": self.calls - before[0],
            "jacobians": self.jacobians - before[1],
        }
