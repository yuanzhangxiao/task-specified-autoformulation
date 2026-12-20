"""Separable nonlinear least squares for a causal input response."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import transfer, waves


@dataclass(frozen=True)
class Family:
    count: int
    clock: bool = False
    gain: bool = False

    def __post_init__(self):
        if self.count not in range(1, 5):
            raise ValueError("One to four responses allowed")

    @property
    def key(self):
        return (
            f"w{self.count}"
            + ("_clock" if self.clock else "")
            + ("_gain" if self.gain else "")
        )


def _array(rows, labels):
    return np.array([[r[y] for y in labels] for r in rows]).transpose(0, 2, 1)


def as_curves(a: np.ndarray, labels: list[str]):
    return [dict(zip(labels, b.T.tolist(), strict=True)) for b in a]


def normalize(rows: list[dict], driver: dict):
    t = np.asarray([row["time"] for row in rows])
    if (
        not np.isfinite(t).all()
        or t.shape[1] < 8
        or not (t[0] == t).all()
        or not np.allclose(np.diff(t[0]), t[0, 1] - t[0, 0], atol=0, rtol=1e-9)
    ):
        raise ValueError("Need one common regular training grid")
    duration = float(t[0, -1] - t[0, 0])
    if duration <= 0.0 or driver["area"] <= 0.0:
        raise ValueError("Need a positive duration and active dose")
    return driver | {"duration": duration}


class Problem:
    """Condition on fixed non-edited dynamics and fit a shared wave expansion.

    The data matrix has two blocks. Level errors are normalized by the
    training SD. First differences use their own RMS so a small derivative
    in a slow response is comparable to a large one in a fast response.
    """

    def __init__(self, m, rows, off, driver, scales, *, slope=0.5, ridge=1e-6):
        self.d = normalize(rows, driver)
        self.names = m["targets"]
        self.std = np.asarray([scales[y] for y in self.names])
        if (
            not np.all(np.isfinite(self.std) & (self.std > 0))
            or slope < 0
            or ridge <= 0
        ):
            raise ValueError("Invalid training normalization")
        self.t = np.asarray(rows[0]["time"])
        self.effects = transfer.Effect(
            m, float(self.t[1] - self.t[0]), len(self.t), scales
        )
        self.pools = waves.Exposure(
            (self.t - self.t[0]) / self.d["duration"], waves.stimuli(self.d, rows)
        )
        observed = _array([r["targets"] for r in rows], self.names)
        self.off = _array(off, self.names)
        self.rhs = (observed - self.off) / self.std
        changes = np.diff(observed / self.std, axis=1)
        self.w = slope / np.maximum(
            np.sqrt((changes**2).mean(axis=(0, 1))), 1 / (len(self.t) - 1)
        )
        self.b = self.transform(self.rhs[..., None]).ravel()
        self.ridge = ridge * (len(self.t) - 1) * len(rows)

    def transform(self, x):
        return np.vstack(
            [
                x[:, 1:].reshape(-1, x.shape[-1]),
                (np.diff(x, axis=1) * self.w[:, None]).reshape(-1, x.shape[-1]),
            ]
        )

    def design(self, terms, gain):
        phi = self.pools.matrix(terms, gain)
        return self.effects.design(phi)

    def predict(self, fit):
        basis = self.design(fit["terms"], fit["gain"])
        response = basis @ np.asarray(fit["coefficients"])
        return as_curves(self.off + response * self.std, self.names)

    def solve(self, terms, gain):
        design = self.transform(self.design(terms, gain))
        gram = design.T @ design
        gram.flat[:: len(gram) + 1] += self.ridge
        coeff = np.linalg.solve(gram, design.T @ self.b)
        res = design @ coeff - self.b
        return coeff, np.concatenate([res, np.sqrt(self.ridge) * coeff])

    def fit(self, family: Family, start: np.ndarray, *, budget: int = 50):
        if np.shape(start) != (family.count, 3) or budget <= 0:
            raise ValueError("Malformed start or budget")
        fields = 3 if family.clock else 2

        def decode(x):
            a = x.reshape(-1, fields)
            return np.column_stack(
                [np.exp(a[:, :2]), a[:, 2] if family.clock else np.zeros(len(a))]
            )

        initial = np.asarray(start, float).copy()
        initial[:, :2] = np.log(initial[:, :2])
        x0 = initial[:, :fields].ravel()

        def residual(x):
            return self.solve(decode(x), family.gain)[1]

        bounds = [
            np.tile(v[:fields], family.count)
            for v in (
                [np.log(0.4), 0.0, 0.0],
                [np.log(min(60.0, (len(self.t) - 1) / 2.0)), np.log(18.0), 2.0],
            )
        ]
        run = least_squares(
            residual,
            np.clip(x0, *bounds),
            bounds=bounds,
            max_nfev=budget,
            ftol=1e-7,
            xtol=1e-7,
        )
        terms = decode(run.x)
        coeff, res = self.solve(terms, family.gain)
        return {
            "family": family.key,
            "terms": terms.tolist(),
            "gain": family.gain,
            "coefficients": coeff.tolist(),
            "scales": dict(zip(self.names, self.std.tolist(), strict=True)),
            "objective": float(res @ res / len(self.b) * 2),
            "evaluations": run.nfev,
            "converged": bool(run.success),
        }
