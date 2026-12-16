"""Profile the two shared insulin rates of the frozen T2-hard 01 graph.

The exact continuous response is linear in six gains given the rates. Retain
all other parameters for full-graph RK4 comparison. This relaxation ignores
protected event, glucose and sign constraints and never selects an incumbent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.signal import lfilter

from autoformalism.research import fit_protection
from autoformalism.staged_topology import content_hash

LABEL = "t2-hard-01"
DRIVER = "insulin_pmol_per_kg_min"
MEAL = "meal_rate_g_per_min"
GAINS = ("pb", "pc0", "pb2", "pg1", "pb1", "pg0")
BASE = 25.5878134642966
GRAPH = "3374c6adcf43688c8f62b7fb30607463c311aa0726a386afdb078bcd308334ad"
FORMULA = "a17f8562e9fd54e3b3e85a4fa07f3ed2e68f5943e278d9254cfa30db066645f6"


def response(k: float, ell: float, inputs: np.ndarray):
    """Return direct and cascade responses to linear interpolants on a unit grid."""
    if not (0 < k < np.inf and 0 < ell < np.inf):
        raise ValueError("Positive rates required")
    # The last two coordinates carry the instantaneous input and its slope.
    # This avoids subtracting near-identical exponentials at coincident poles.
    a = np.array([[-k, 1, 0, 0], [0, -ell, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
    h = expm(a)
    t = np.arange(inputs.shape[1])
    impulse = lfilter([1], [1, -h[0, 0]], h[0, 1] * np.r_[0, np.exp(-ell * t[:-1])])
    left = inputs[:, :-1]
    change = np.diff(inputs, axis=1)

    def drive(j):
        return np.pad(h[j, 2] * left + h[j, 3] * change, ((0, 0), (1, 0)))

    z = lfilter([1], [1, -h[1, 1]], drive(1))
    cascade = lfilter(
        [1], [1, -h[0, 0]], drive(0) + h[0, 1] * np.pad(z[:, :-1], ((0, 0), (1, 0)))
    )
    direct = z + (ell - k) * cascade
    return direct, cascade, impulse


def mandatory(report: dict) -> dict:
    pairs = [
        p for p in report["contrasts"]["pairs"] if p["mandatory"] and p["informative"]
    ]
    if len(pairs) != 1 or (
        pairs[0]["on"],
        pairs[0]["off"],
        pairs[0]["target"],
        pairs[0]["driver"],
        pairs[0]["start"],
        pairs[0]["peak_time"],
    ) != ("train_015", "train_003", "I", DRIVER, 30, 44):
        raise ValueError("Unexpected mandatory contrast")
    return pairs[0]


@dataclass
class Profile:
    insulin: np.ndarray
    forcing: np.ndarray
    sd: float
    cap: float
    anchor: dict

    @classmethod
    def from_training(cls, e, record):
        if (
            content_hash(e.graph) != GRAPH
            or content_hash(e.formula) != FORMULA
            or [t.trajectory_id for t in e.rows] != [f"train_{i:03}" for i in range(16)]
            or any(
                not np.array_equal(t.time, np.arange(301))
                or set(t.auxiliaries["Uii"]) != {1.0}
                for t in e.rows
            )
        ):
            raise ValueError(
                "The derivation requires the frozen graph and training grid"
            )
        y = np.array([t.targets["I"] for t in e.rows])
        m = np.array([t.inputs[MEAL] for t in e.rows])
        u = np.array([t.inputs[DRIVER] for t in e.rows])
        if (
            not np.array_equal(m[3], m[15])
            or np.any(m[3, 10:] != 0)
            or y[3, 0] != y[15, 0]
            or np.any(u[:15] != 0)
            or not np.array_equal(u[15], np.pad(np.full(15, 0.35), (30, 256)))
        ):
            raise ValueError("Unmatched meal, preparation or exposure")
        refs = [record["before"], record["report"]]
        for ref in refs:
            mandatory(ref)
        limit = min(fit_protection.limits(v)["per_target"]["I"] for v in refs)
        return cls(
            y,
            np.vstack((m, u)),
            float(e.scales["I"]),
            limit + fit_protection.ROUND_OFF,
            record["fit"]["parameters"],
        )

    @property
    def rates(self):
        return np.exp([self.anchor["pr"], self.anchor["pr0"]])

    @property
    def dose(self):
        return (self.insulin[15] - self.insulin[3])[30:]

    def design(self, k, ell):
        direct, double, initial = response(k, ell, self.forcing)
        t = np.arange(self.insulin.shape[1])
        offset = BASE + (self.insulin[:, 0:1] - BASE) * np.exp(-k * t)
        a = np.stack(
            [
                np.broadcast_to(x, offset.shape)
                for x in (
                    -np.expm1(-k * t) / k,
                    initial,
                    direct[:16],
                    double[:16],
                    direct[16:],
                    double[16:],
                )
            ],
            axis=-1,
        )
        return offset, a

    def solve(self, k, ell):
        """The gains minimizing total insulin loss and dose loss may differ."""
        offset, a = self.design(k, ell)
        g = np.linalg.lstsq(
            a.reshape(-1, 6), (self.insulin - offset).ravel(), rcond=None
        )[0]
        on = a[15, 30:, -2:]
        h = np.linalg.lstsq(on, self.dose, rcond=None)[0]

        def item(gains):
            d = on @ gains[-2:]
            y = offset + a @ gains
            return {
                "parameters": self.anchor
                | dict(zip(GAINS, gains.tolist(), strict=True))
                | {"pr": math.log(k), "pr0": math.log(ell)},
                "insulin_nmse": float(
                    np.mean(((y - self.insulin)[:, 1:] / self.sd) ** 2)
                ),
                "wave": float(
                    np.linalg.norm(d - self.dose) / np.linalg.norm(self.dose)
                ),
                "at_peak": float(d[14]),
                "peak_error": float(abs(d[14] / self.dose[14] - 1)),
                "insulin_minimum": float(y.min()),
            }

        return {
            "rates": [float(k), float(ell)],
            "pooled": item(g),
            "dose": item(np.r_[g[:-2], h]),
        }

    def optimize(self, start, objective):
        """Explore a bounded numerical range separately from the all-rates test."""
        if objective not in ("dose", "pooled", "compromise"):
            raise ValueError("Unknown profile")

        def score(x):
            r = self.solve(*np.exp(x))
            meal = math.sqrt(r["pooled"]["insulin_nmse"] / self.cap)
            wave = r["dose"]["wave"] / 0.50
            return {"pooled": meal, "dose": wave, "compromise": max(meal, wave)}[
                objective
            ]

        q = minimize(
            score,
            np.log(start),
            bounds=[(math.log(0.0001), math.log(1.0))] * 2,
            method="Nelder-Mead",
            options={"maxfev": 420, "fatol": 1e-10, "xatol": 1e-8},
        )
        return {
            "start": list(map(float, start)),
            "objective": objective,
            "success": bool(q.success),
            "calls": q.nfev,
            "score": float(q.fun),
            **self.solve(*np.exp(q.x)),
        }
