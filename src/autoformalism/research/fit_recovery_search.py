"""Budgeted continuation of the pooled training loss on one fixed RK4 grid.

The regular rollout produces residuals and certifies sampled feasibility of
each saved iterate. A separate forward tangent sweep differentiates the same
initializer, integrator and readout. Replay and stopping policy are external.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.staged_fit_search import Search, weights


def _tangent(engine: Search):
    """Compile the derivative of each step once, then propagate all columns."""
    model = engine.model
    ca = model.ca
    active = np.flatnonzero(engine.free).tolist()
    n, m = len(model.states), len(active)
    p = ca.SX.sym("parameters", len(engine.keys))
    z = ca.SX.sym("initial", len(model.readings))
    x0 = model.initialize(p, z)
    init = ca.Function(
        "initial_sensitivity",
        [p, z],
        [ca.vertcat(x0, ca.vec(ca.jacobian(x0, p)[:, active]))],
    )

    def lift(function, *, propagate: bool):
        aug = ca.SX.sym("augmented", n * (1 + m))
        x, tangent = aug[:n], ca.reshape(aug[n:], n, m)
        args = [
            ca.SX.sym("arg", *function.size_in(i)) for i in range(2, function.n_in())
        ]
        output = function(x, p, *args)
        # dF/dp = F_x (dx/dp) + F_p. Never treat hidden initials as observed.
        total = ca.jacobian(output, x) @ tangent + ca.jacobian(output, p)[:, active]
        value = ca.vertcat(output, ca.vec(total)) if propagate else ca.vec(total)
        return ca.Function("advance" if propagate else "emit", [aug, p, *args], [value])

    step = lift(model.step, propagate=True)
    observe = lift(model.observe, propagate=False)

    def compile_flow(size: int):
        params = ca.MX.sym("p", len(engine.keys))
        readings = ca.MX.sym("z", len(model.readings))
        u = ca.MX.sym("u", len(model.forcings), size)
        dt = ca.MX.sym("d", 1, size - 1)
        initial = init(params, readings)
        xs = step.mapaccum(size - 1)(
            initial, ca.repmat(params, 1, size - 1), u[:, :-1], u[:, 1:], dt
        )
        dy = observe.map(size)(ca.horzcat(initial, xs), ca.repmat(params, 1, size), u)
        return ca.Function("tangent", [params, readings, u, dt], [dy])

    flows = {k: compile_flow(k) for k in sorted({len(r.time) for r in engine.rows})}
    records = [
        (flows[len(row.time)], tuple(ca.DM(a) for a in args))
        for row, (_, args) in zip(engine.rows, engine.records, strict=True)
    ]

    def columns(params: np.ndarray) -> np.ndarray:
        # ca.vec stacks targets inside each parameter. Search concatenates
        # trajectories along the sample axis before flattening in C order.
        panels = [
            flow(params, *args).full().reshape(m, len(engine.names), -1)
            for flow, args in records
        ]
        return np.concatenate(panels, axis=2).transpose(1, 2, 0)

    return columns


class _Trials:
    """Track feasible checkpoints even if a later derivative or trial fails."""

    def __init__(self, engine: Search, origin: np.ndarray, budget: int):
        self.engine = engine
        self.origin = origin
        self.units = np.maximum(engine.units, abs(origin))[engine.free]
        self.scale = weights(engine.rows, engine.names, [], []) / engine.scale[:, None]
        self.budget = budget
        self.calls = self.jacobians = self.failures = self.feasible = 0
        self.initial = self.best = self.best_call = self.loss = None
        self.last = self.last_loss = self.columns = None
        self.linearization = self.linearization_loss = None
        self.trace = []

    def vector(self, z: np.ndarray) -> np.ndarray:
        x = self.origin.copy()
        x[self.engine.free] += z * self.units
        return x

    def charge(self) -> None:
        if self.calls >= self.budget:
            raise TimeoutError
        self.calls += 1

    def residual(self, z: np.ndarray) -> np.ndarray:
        self.charge()
        self.last = self.last_loss = None
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                x = self.vector(z)
                if not np.isfinite(x).all():
                    raise ArithmeticError("Nonfinite trial")
                values = self.engine.model.run(self.engine.records, x)
                predictions = np.concatenate([y for y, _ in values], axis=1)
                residual = (predictions - self.engine.obs) * self.scale
                loss = float(np.mean(residual**2))
        except (ArithmeticError, RuntimeError):
            self.failures += 1
            return np.full(self.engine.obs.size, 1e10)

        if self.calls == 1:
            self.initial = loss
        self.last = z.copy()
        # A finite infeasible start may be recovered. Only feasible points
        # can become a checkpoint or an accepted optimizer endpoint.
        if self.engine._admissible(values):
            self.feasible += 1
            self.last_loss = loss
            if self.loss is None or loss <= self.loss:
                self.best, self.loss, self.best_call = x, loss, self.calls
        if not self.trace or self.calls >= 2 * self.trace[-1]["calls"]:
            self.trace.append({"calls": self.calls, "best": self.loss})
        return residual.ravel()

    def jacobian(self, z: np.ndarray) -> np.ndarray:
        self.charge()
        self.jacobians += 1
        try:
            if self.last is None or not np.array_equal(self.last, z):
                raise ArithmeticError("Cannot differentiate a failed trial")
            if self.columns is None:
                self.columns = _tangent(self.engine)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                J = self.columns(self.vector(z)) * self.scale[..., None] * self.units
                if not np.isfinite(J).all():
                    raise ArithmeticError("Unresolved rollout tangent")
            # TRF can stop after a rejected trial. Its terminal point must be
            # the latest accepted linearization, not the latest residual.
            self.linearization, self.linearization_loss = z.copy(), self.last_loss
            return J.reshape(self.engine.obs.size, len(self.units))
        except (ArithmeticError, RuntimeError) as error:
            self.failures += 1
            raise ArithmeticError("Unresolved rollout tangent") from error


def recover(engine: Search, parameters: dict, *, budget: int) -> dict:
    """Fit one shared coefficient vector with fixed, start-centered scaling.

    The budget covers both residual and analytic Jacobian panel evaluations.
    Numerical success alone cannot certify convergence or parameter accuracy.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive integer evaluation budget")
    if set(parameters) != set(engine.keys):
        raise ValueError("Expected all and only the declared parameters")
    origin = engine.vector(parameters)
    if not np.isfinite(origin).all() or np.any(
        origin[~engine.free] != engine.start[~engine.free]
    ):
        raise ValueError("Invalid or changed fixed parameters")

    trials = _Trials(engine, origin, budget)
    zero = np.zeros(len(trials.units))
    success = False
    terminal = terminal_loss = optimality = None
    try:
        if zero.size:
            solution = least_squares(
                trials.residual,
                zero,
                jac=trials.jacobian,
                x_scale=1.0,
                max_nfev=budget + 1,
            )
            stop = str(solution.message) if solution.success else "solver_limit"
            if np.isfinite(solution.optimality):
                optimality = float(solution.optimality)
            if solution.success and np.array_equal(solution.x, trials.linearization):
                terminal = trials.vector(solution.x)
                terminal_loss = trials.linearization_loss
                success = terminal_loss is not None
                if not success:
                    stop = "infeasible_terminal"
            elif solution.success:
                stop = "unverified_terminal"
        else:
            trials.residual(zero)
            success = trials.loss is not None
            terminal, terminal_loss = origin, trials.loss
            stop = "fixed" if success else "infeasible_terminal"
    except TimeoutError:
        stop = "budget"
    except (ArithmeticError, np.linalg.LinAlgError):
        stop = "numerical_failure"

    def pack(x: np.ndarray | None) -> dict | None:
        return None if x is None else dict(zip(engine.keys, x.tolist(), strict=True))

    return {
        "parameters": pack(trials.best),
        "terminal": pack(terminal),
        "terminal_matches": bool(success and np.array_equal(terminal, trials.best)),
        "success": success,
        "objective": trials.loss,
        "stop": stop,
        "calls": trials.calls,
        "jacobians": trials.jacobians,
        "failures": trials.failures,
        "progress": {
            "initial_objective": trials.initial,
            "best_call": trials.best_call,
            "feasible_evaluations": trials.feasible,
            "terminal_objective": terminal_loss,
            "optimality": optimality,
            "trace": trials.trace,
        },
    }
