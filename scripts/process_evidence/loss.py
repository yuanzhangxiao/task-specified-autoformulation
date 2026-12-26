"""Evaluate one uninterrupted trajectory and optional fixed training contrasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts import controlled_recovery
from scripts.feedback_paths.integrate import Data, Field
from scripts.joint_fitting.objective import Kernel, Point

LIMIT = 108


def projections(b, rows, claims):
    """A training event can supply more than one matching control."""
    pairs = []
    for s, t in sorted(
        {(c["source"], c["target"]) for c in claims if c["kind"] == "adaptation"}
    ):
        for item in controlled_recovery.contrasts(b, rows, s, t):
            pairs.append(item | {"index": b.y.index(t)})
    return pairs


@dataclass(frozen=True)
class Design:
    """Linear projections on output errors. Every initial error is exactly zero."""

    sizes: np.ndarray
    pairs: list[dict]

    def apply(self, x: np.ndarray):
        if x.shape[1] != self.sizes.sum():
            raise ValueError("Wrong lengths in the response design")
        weights = sum(r["weight"] for r in self.pairs)
        pieces = {}
        out = []
        for row in self.pairs:
            i = row["index"]
            if i not in pieces:
                parts = np.split(x[i], self.sizes.cumsum()[:-1], axis=0)
                pieces[i] = [np.concatenate([np.zeros_like(p[:1]), p]) for p in parts]
            w = np.sqrt(row["weight"] / (4 * weights))
            for mode in ("absolute", "controlled"):
                values = controlled_recovery.project(row, pieces[i], mode)
                out.extend(w * v for v in values)
        return np.asarray(out)


class Fit:
    """Least squares using the same normalized loss on all fitting schedules.

    An optional second mean squared error covers the four projections per
    supported contrast. The ordinary objective still ranks different models.
    """

    def __init__(
        self, data: Data, field: Field | None, run: Kernel, profiles: list, budget: int
    ):
        if not 1 <= budget <= LIMIT:
            raise ValueError("Invalid sensitivity allowance")
        self.data, self.field, self.run = data, field, run
        self.design = Design(data.mesh.batch.sizes, profiles)
        sizes = self.design.sizes
        self.weight = data.mesh.weight[:, None]
        self.ny = len(self.weight)
        self.nyobs = data.reference.size
        self.sample = np.repeat(np.sqrt(sizes.sum() / (sizes * len(sizes))), sizes)
        self.budget = budget
        self.calls = self.bad = 0
        self.cache = None
        self.points: list[Point] = []
        self.status = "unstarted"
        domains = (*data.mesh.domains, *(field.model.hidden if field else ()))
        self.domains = [
            (i, k)
            for i, k in enumerate(domains)
            if k in {"stock", "nonnegative", "positive"}
        ]
        self.size = (
            self.nyobs + len(self.domains) * len(self.sample) + 4 * len(profiles)
        )

    def residual(self, p, x, jac):
        """Use the established one-sided domain penalties, then audit finely."""
        e = (x[: self.ny] - self.data.reference) * self.weight
        d = jac[: self.ny] * self.weight[:, :, None]
        r = [(e * self.sample).ravel()]
        j = [(d * self.sample[None, :, None]).reshape(-1, p.size)]
        if self.design.pairs:
            r.append(self.design.apply(e) * np.sqrt(self.nyobs))
            j.append(self.design.apply(d) * np.sqrt(self.nyobs))
        loss = sum(float(v @ v) for v in r) / self.nyobs
        feasible = True
        for i, kind in self.domains:
            scale = self.sample if i >= self.ny else self.weight[i] * self.sample
            values = x[i]
            slope = jac[i]
            if self.field and i in self.field.initials:
                slope = slope.copy()
                slope[:, self.field.initials[i]] += 1
            minimum = np.min(values)
            if minimum < 0 or (kind == "positive" and minimum == 0):
                feasible = False
            floor = 1e-5 / self.weight[i, 0] if kind == "positive" else 0.0
            r.append(16 * scale * np.minimum(values - floor, 0.0))
            j.append(slope * (16 * scale * (values < floor))[:, None])
        self.points.append(Point(p.copy(), loss, feasible))
        return np.concatenate(r), np.vstack(j)

    def evaluate(self, p):
        if self.cache is not None and np.array_equal(self.cache[0], p):
            return self.cache[1]
        if self.calls >= self.budget:
            raise RuntimeError("Exhausted training allowance")
        self.calls += 1
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values, jac = self.run(p)
            x = self.field.values(values, p) if self.field else values
            if (
                np.isfinite(x).all()
                and np.isfinite(jac).all()
                and np.max(abs(x)) <= 1e6
                and np.max(abs(jac)) <= 1e15
            ):
                pair = self.residual(p, x, jac)
            else:
                self.bad += 1
                pair = (np.full(self.size, 1.0e9), np.zeros((self.size, len(p))))
        self.cache = p.copy(), pair
        return pair

    def solve(self, initial, lo, hi):
        p = np.asarray(initial, dtype=float).copy()
        if p.shape != lo.shape or not np.isfinite(p).all():
            raise ValueError("Invalid training initialization")
        n = len(self.field.model.flows) if self.field else 3
        for _ in range(min(7, self.budget)):
            gap = np.minimum(1e-9 * (1 + hi - lo), 0.25 * (hi - lo))
            p = np.clip(p, lo + gap, hi - gap)
            self.evaluate(p)
            if self.points:
                break
            p[:n] *= 0.25
        if not self.points:
            self.status = "unstable"
            return p
        try:
            result = least_squares(
                lambda v: self.evaluate(v)[0],
                p,
                jac=lambda v: self.evaluate(v)[1],
                bounds=(lo, hi),
                x_scale="jac",
                max_nfev=self.budget - self.calls + 1,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            self.status = type(exc).__name__
            return self.points[-1].theta
        self.status = f"trf_{result.status}"
        return result.x

    def log(self):
        return {
            "calls": self.calls,
            "unstable": self.bad,
            "feasible": sum(pt.feasible for pt in self.points),
            "cap": self.budget,
            "termination": self.status,
        }
