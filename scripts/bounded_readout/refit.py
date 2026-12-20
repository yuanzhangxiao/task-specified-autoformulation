"""Matched local refits for bounded sources with fixed leakage.

Only the hidden part and the argument of the nonlinearity need nonlinear
optimization. At each iterate bias and amplitude are profiled exactly on
the *same* simulated trajectory, including for the level-only control.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts.orion_cycles import model as cycle
from scripts.orion_feedback.model import _seal
from scripts.orion_stability import model as cubic

from . import bounds, projection

FAMILIES = {"cubic": cubic, "cycle": cycle}
ARMS = {
    "box": (False, False),
    "envelope": (True, False),
    "rate": (False, True),
    "both": (True, True),
}
SCHEDULE = ((1, 120), (2, 40))
RO = ("bias", "amplitude")
DECAY = "output_rate"


def point(family, model: dict) -> np.ndarray:
    if (
        model.get("protocol") != family.VERSION
        or model.get("equations") != family.equations()
    ):
        raise ValueError("Readout family differs")
    p = np.asarray([model["parameters"][k] for k in family.NAMES], float)
    if not np.all((p >= family.LOW) & (p <= family.HIGH)):
        raise ValueError("Expected an admissible parameter vector")
    return p


def audit(data, family, model):
    p = point(family, model)
    return bounds.describe(data, *(p[family.NAMES.index(k)] for k in (DECAY, *RO)))


@dataclass(frozen=True)
class Step:
    parameters: np.ndarray
    residual: np.ndarray
    jacobian: np.ndarray


class Drive:
    """Apply the exact observed-interval source operator to rollout residuals."""

    def __init__(self, data, d):
        delta = np.concatenate([np.diff(e.t) for e in data])
        self.rate = d
        _, self.gain = bounds.transition(delta, d)
        self.start = np.cumsum([0, *(len(e.t) - 1 for e in data[:-1])])
        obs = np.concatenate([bounds.rates(e.t, e.y, d) for e in data])
        self.limits = (float(obs.min()), float(obs.max()))
        self.observations = obs

    def __call__(self, raw):
        if raw.ndim != 2 or len(raw) != len(self.gain):
            raise ValueError("Expected post-start residuals and derivatives")
        lag = np.roll(raw, 1, axis=0)
        lag[self.start] = 0.0
        return self.rate * lag + (raw - lag) / self.gain[:, None]


class Objective:
    """One fixed-leakage, fixed-resolution separable least-squares problem."""

    def __init__(self, family, data, simulator, initial, arm):
        limit, source = ARMS[arm]
        self.template = initial.copy()
        self.sim = simulator
        idx = family.NAMES.index
        self.ro = [idx(k) for k in RO]
        self.free = np.asarray(
            [i for i, k in enumerate(family.NAMES) if k not in (*RO, DECAY)]
        )
        self.bounds = (family.LOW[self.free], family.HIGH[self.free])
        self.drive = Drive(data, initial[idx(DECAY)])
        self.region = projection.Polygon(
            [family.BOX[k] for k in RO],
            self.drive.limits if limit else None,
        )
        self.rate_weight = 0.0
        if source:
            s = self.drive.observations
            center = np.average(s, weights=self.sim.w**2)
            sd = float(np.linalg.norm((s - center) * self.sim.w))
            if not np.isfinite(sd) or sd < 1.0e-8:
                raise ValueError("Drive lacks resolved variation")
            self.rate_weight = 1.0 / sd
        self.last = None
        self.out = None
        self.rejected = 0

    def evaluate(self, par):
        p = self.template.copy()
        p[self.free] = par
        # Bias and amplitude do not feed the hidden dynamics. In both
        # integrators the rollout is affine in them for any fixed mesh.
        level, grad = self.sim.evaluate(p)
        columns = grad[:, self.ro]
        fixed = level - self.sim.y - columns @ p[self.ro]
        linear = grad[:, self.free] / p[self.ro[1]]
        raw = np.column_stack((fixed, columns, linear))
        weighted = raw * self.sim.w[:, None]
        if self.rate_weight:
            source = self.drive(raw) * (self.rate_weight * self.sim.w[:, None])
            weighted = np.vstack((weighted, source))
        beta, err, jac = projection.profile(
            self.region, weighted[:, 1:3], weighted[:, 0], weighted[:, 3:]
        )
        p[self.ro] = beta
        if not (np.isfinite(err).all() and np.isfinite(jac).all()):
            raise ValueError("Profiled step was nonfinite")
        return Step(p, err, jac)

    def cached(self, x):
        if self.last is None or not np.array_equal(self.last, x):
            result = self.evaluate(x)
            self.last = x.copy()
            self.out = result
        return self.out

    def solve(self, budget):
        start = self.template[self.free]
        initial = self.cached(start)

        def residual(x):
            try:
                return self.cached(x).residual
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                # Only trial steps can be rejected here. An invalid initial
                # condition or accepted endpoint is an explicit failure.
                self.rejected += 1
                return np.full_like(initial.residual, 1.0e12)

        result = least_squares(
            residual,
            start,
            jac=lambda x: self.cached(x).jacobian,
            bounds=self.bounds,
            max_nfev=budget,
            x_scale="jac",
            ftol=1.0e-10,
            xtol=1.0e-10,
            gtol=1.0e-10,
        )
        end = self.cached(result.x)
        return {
            "start_objective": float(initial.residual @ initial.residual),
            "objective": float(end.residual @ end.residual),
            "rate_weight": self.rate_weight,
            "converged": bool(result.success),
            "nfev": int(result.nfev),
            "budget": budget,
            "rejected": self.rejected,
            "message": str(result.message),
            "point": end.parameters.tolist(),
        }


class Matched:
    """Pair alternative losses at identical starting equations and local caps."""

    def __init__(self, family, data, model):
        self.family = family
        self.data = data
        self.parent = model
        self.initial = point(family, model)
        self.judge = family.search.Judge(data)
        self.simulators = {2: self.judge.sim}

    def step(self, arm, initial, factor, budget):
        if factor not in self.simulators:
            self.simulators[factor] = self.family.search.Shooting(self.data, factor)
        obj = Objective(
            self.family,
            self.data,
            self.simulators[factor],
            np.asarray(initial, float),
            arm,
        )
        return obj.solve(budget)

    def candidate(self, arm, stages):
        """Retain the original grammar and all training and mesh checks."""
        p = stages[-1]["point"]
        results = self.judge.certify(p)
        risk = self.judge.assess(p)
        work = {
            **self.parent["work"],
            "additional_evaluations": sum(x["nfev"] for x in stages),
        }
        return _seal(
            {
                **{k: v for k, v in self.parent.items() if k != "artifact_sha256"},
                "parameters": dict(zip(self.family.NAMES, p, strict=True)),
                "route": "profile-" + arm,
                "optimizer": {
                    "selection": risk,
                    "stages": stages,
                    "fixed": [DECAY],
                    "profiled": list(RO),
                    "parent": self.parent["artifact_sha256"],
                },
                "work": work,
                "audit": results,
                "training_nmse": results["training_nmse"],
                "converged": stages[-1]["converged"],
            }
        )
