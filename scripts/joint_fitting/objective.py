"""Training residuals and exact discrete sensitivities for one unchanged graph."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import casadi as ca
import numpy as np
from scipy.optimize import least_squares

from scripts.feedback_paths.integrate import Data, Field, Integrator

Pair = tuple[np.ndarray, np.ndarray]
Kernel = Callable[[np.ndarray], Pair]


def window_mask(sizes: np.ndarray) -> np.ndarray:
    """Replace measured coordinates once per ceil(sqrt(n)) sample intervals."""
    return np.concatenate([np.arange(n) % int(np.ceil(np.sqrt(n))) == 0 for n in sizes])


def windows(sim: Integrator, data: Data) -> Kernel:
    """Only target states reset within an event. Differentiate hidden carryover."""
    if not sim.tangent:
        raise ValueError("Need a training integrator with sensitivities")
    joint = ca.SX.sym("joint", sim.start.size)
    measured = ca.SX.sym("observed", sim.ny)
    replace = ca.SX.sym("replace")
    args = [ca.SX.sym(f"a{i}", sim.step.size1_in(i)) for i in range(1, 7)]
    dz = ca.reshape(joint[sim.nx :], sim.nx, sim.size)
    state = ca.vertcat(measured, joint[sim.ny : sim.nx])
    jac = ca.vertcat(ca.SX.zeros(sim.ny, sim.size), dz[sim.ny :, :])
    first = ca.if_else(replace, ca.vertcat(state, ca.vec(jac)), joint)
    step = ca.Function(
        "segment", [joint, measured, replace, *args], [sim.step(first, *args)]
    ).mapaccum(sim.n)
    mask = window_mask(data.mesh.batch.sizes)[None, :]

    def run(p: np.ndarray) -> Pair:
        parameters = np.broadcast_to(p[:, None], (sim.size, sim.n))
        return sim.unpack(step(sim.start, data.prior, mask, *sim.args, parameters))

    return run


@dataclass(frozen=True)
class Point:
    """One finite point evaluated on the current optimization mesh."""

    theta: np.ndarray
    loss: float
    feasible: bool


class Objective:
    """Count each simulation, including rejected points and nonfinite probes."""

    def __init__(self, field: Field, data: Data, kernel: Kernel, budget: int):
        if type(budget) is not int or budget < 1:
            raise ValueError("Positive evaluation budget required")
        self.field, self.data, self.kernel = field, data, kernel
        n = data.mesh.batch.sizes
        self.sample = np.repeat(np.sqrt(n.sum() / (len(n) * n)), n)
        self.ny = len(data.mesh.unit)
        kinds = (*data.mesh.domains, *field.model.hidden)
        self.domains = [
            (i, name)
            for i, name in enumerate(kinds)
            if name in ("stock", "positive", "nonnegative")
        ]
        self.size = (self.ny + len(self.domains)) * self.sample.size
        self.budget = budget
        self.calls = self.failed = 0
        self.status = "unstarted"
        self.history: list[Point] = []
        self.cache: tuple[np.ndarray, Pair] | None = None

    def _valid(self, p: np.ndarray, x: np.ndarray, jac: np.ndarray) -> Pair:
        """A continuous squared one-sided penalty supplements the data loss."""
        weight = self.data.mesh.weight[:, None] * self.sample
        r = (x[: self.ny] - self.data.reference) * weight
        rows = [r.ravel()]
        slopes = [(jac[: self.ny] * weight[:, :, None]).reshape(-1, p.size)]
        feasible = True
        for k, kind in self.domains:
            scale = self.sample if k >= self.ny else weight[k]
            value = x[k]
            slope = jac[k]
            if k in self.field.initials:
                # Propagation uses z(t)-z(0). Feasibility concerns z(t).
                slope = slope.copy()
                slope[:, self.field.initials[k]] += 1
            floor = 1e-5 / self.data.mesh.weight[k] if kind == "positive" else 0.0
            min_value = np.min(value)
            if min_value < 0 or (kind == "positive" and min_value == 0):
                feasible = False
            rows.append(16 * scale * np.minimum(0, value - floor))
            slopes.append(slope * (16 * scale * (value < floor))[:, None])
        self.history.append(Point(p.copy(), float(np.mean(r**2)), feasible))
        return np.concatenate(rows), np.vstack(slopes)

    def evaluate(self, p: np.ndarray) -> Pair:
        if self.cache is not None and np.array_equal(p, self.cache[0]):
            return self.cache[1]
        if self.calls >= self.budget:
            raise RuntimeError("Recovery budget exhausted")
        self.calls += 1
        with np.errstate(over="ignore", invalid="ignore"):
            v, jac = self.kernel(p)
            x = self.field.values(v, p)
            if (
                np.isfinite(x).all()
                and np.isfinite(jac).all()
                and np.max(abs(x)) <= 1e6
                and np.max(abs(jac)) <= 1e15
            ):
                result = self._valid(p, x, jac)
            else:
                self.failed += 1
                result = np.full(self.size, 1e9), np.zeros((self.size, len(p)))
        self.cache = p.copy(), result
        return result

    def solve(
        self, initial: np.ndarray, low: np.ndarray, high: np.ndarray
    ) -> np.ndarray:
        """Shrink unstable gains and apply trust-region reflective least squares."""
        p = initial.copy()
        for _ in range(min(7, self.budget)):
            gap = np.minimum((high - low) / 4, 1e-9 * (1 + high - low))
            p = np.clip(p, low + gap, high - gap)
            self.evaluate(p)
            if self.history:
                break
            p[: len(self.field.model.flows)] *= 0.25
        if not self.history:
            self.status = "unstable_start"
            return p
        try:
            fit = least_squares(
                lambda a: self.evaluate(a)[0],
                p,
                jac=lambda a: self.evaluate(a)[1],
                bounds=(low, high),
                x_scale="jac",
                max_nfev=self.budget - self.calls + 1,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
        except (np.linalg.LinAlgError, ArithmeticError) as exc:
            self.status = type(exc).__name__
            return self.history[-1].theta.copy()
        self.status = f"trf_{fit.status}"
        return fit.x

    def work(self) -> dict:
        return {
            "status": self.status,
            "calls": self.calls,
            "unstable": self.failed,
            "feasible": sum(t.feasible for t in self.history),
            "limit": self.budget,
        }
