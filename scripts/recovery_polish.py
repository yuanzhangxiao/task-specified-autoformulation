"""Jointly re-open all active parameters after the conditional solve."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.fit_recovery_search import _tangent
from scripts.profile_recovery import Profile

PRIOR = 0.02


class Objective:
    """A fixed training objective shared by both local starts."""

    def __init__(self, e, anchor):
        self.e = e
        self.profile = Profile(e)
        self.x = e.vector(anchor)
        self.units = np.maximum(np.abs(self.x), e.units)[e.free]
        self.tangent = _tangent(e)
        self.slack = (e.obs - self.profile.floor) / self.profile.scale
        self.jacobians = 0
        self.cached = None

    def values(self, z):
        x = self.x.copy()
        x[self.e.free] += z * self.units
        return x

    def evaluate(self, z, jac=False):
        x = self.values(z)
        if self.cached is None or not np.array_equal(self.cached[0], z):
            self.cached = (z.copy(), self.profile.error(x))
        err = self.cached[1]
        if jac:
            self.jacobians += 1
            stack = self.tangent(x) * self.units / self.profile.scale[:, :, None]
        else:
            stack = err[..., None]
        # Units are training standard deviations. Keep the penalty on the
        # interior side of the final independently checked physical domain.
        guard = (
            stack * (err + self.slack < 0)[..., None]
            if jac
            else np.minimum(0, err + self.slack)[..., None]
        )
        output = np.vstack(
            (
                self.profile.matrix(stack),
                guard.reshape(-1, stack.shape[-1]),
                PRIOR * (np.eye(len(z)) if jac else z[:, None]),
            )
        )

        if not np.isfinite(output).all():
            raise ArithmeticError("Nonfinite response or sensitivity")
        return output

    def solve(self, index, limit):
        if index not in (0, 1):
            raise ValueError("Two starts required")
        z = np.zeros(len(self.units))
        if index:
            move = 0.25 * np.random.default_rng(731).standard_normal(len(z))
            # Backtrack the displacement in output space when gains cancel.
            threshold = max(1.75 * np.linalg.norm(self.evaluate(z)), 1e-5)
            for _ in range(20):
                try:
                    if np.linalg.norm(self.evaluate(move)) <= threshold:
                        z = move
                        break
                except ArithmeticError:
                    pass
                move *= 0.5
            else:
                raise ArithmeticError("No stable second start")

        def params(x):
            return dict(zip(self.e.keys, self.values(x).tolist(), strict=True))

        size = self.evaluate(z).size

        def fun(w):
            try:
                return self.evaluate(w).ravel()
            except ArithmeticError:
                return np.full(size, np.nan)

        result = least_squares(
            fun,
            z,
            jac=lambda w: self.evaluate(w, True),
            x_scale="jac",
            max_nfev=limit,
            ftol=1e-7,
            xtol=1e-10,
            gtol=1e-9,
        )
        return {
            "initial": params(z),
            "parameters": params(result.x),
            "objective": float(2 * result.cost),
            "calls": self.profile.calls,
            "jacobians": self.jacobians,
            "stop": result.message,
            "optimality": float(result.optimality),
            "success": bool(result.success),
        }
