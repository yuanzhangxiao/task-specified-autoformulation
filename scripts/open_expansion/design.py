"""Exact linear-gain profiling for forced scalar ODEs, with numerical quadrature.

Each forecast uses the observed start and the supplied input schedules.
Later outputs are used solely for training residuals or after prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .formula import compile_form


@dataclass(frozen=True)
class Design:
    names: tuple[str, ...]
    raw: np.ndarray
    inputs: dict[str, np.ndarray]
    kernel: np.ndarray
    carries: tuple[np.ndarray, ...]
    weights: np.ndarray

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(map(len, self.carries))

    def response(self, values: np.ndarray) -> np.ndarray:
        """Apply the zero-start convolution to a column of rate evaluations."""
        flat = np.asarray(values, dtype=float)
        n = self.kernel.size
        if flat.ndim != 1 or len(flat) < n:
            raise ValueError("Expected a real column at every integration node")
        increments = np.einsum(
            "ij,ij->i", self.kernel, flat[:n].reshape(self.kernel.shape)
        )
        pos = 0
        for factors in self.carries:
            v = increments[pos : pos + len(factors)]
            if factors[-1] > 1e-8:
                v[:] = factors * np.cumsum(v / factors)
            else:
                step = factors[1:] / factors[:-1] if factors[-1] > 0 else None
                if step is None:
                    raise ValueError(
                        "Split unusually long decay horizons before integration"
                    )
                for j, h in enumerate(step, 1):
                    v[j] += h * v[j - 1]
            pos += len(factors)
        return increments

    def parent(self) -> np.ndarray:
        return np.column_stack(
            [
                self.response(np.ones(self.kernel.size)),
                *(self.response(u) for u in self.raw),
            ]
        )

    def column(self, term: dict) -> np.ndarray:
        return self.response(rate(term, self.inputs))

    def target(self, rows: list[dict], target: str) -> np.ndarray:
        parts = []
        for row, carry in zip(rows, self.carries, strict=True):
            y = np.asarray(row["targets"][target], float)
            if y.shape != (len(carry) + 1,) or not np.isfinite(y).all():
                raise ValueError("Expected observed training targets")
            parts.append(y[1:] - carry * y[0])
        return np.concatenate(parts)

    def predict(self, start: list[float], model: dict) -> list[np.ndarray]:
        """Roll out from fixed model data and supplied initial levels only."""
        beta = np.array(model["beta"])
        k = 1 + len(self.names)
        out = self.parent() @ beta[:k]
        for term, g in zip(model["terms"], beta[k:], strict=True):
            out += g * self.column(term)
        predictions = []
        pos = 0
        for initial, carry in zip(start, self.carries, strict=True):
            y = out[pos : pos + len(carry)] + initial * carry
            if not np.isfinite(y).all():
                raise ArithmeticError("Nonfinite predictions")
            predictions.append(y)
            pos += len(carry)
        return predictions


def build(
    rows: list[dict],
    names: tuple[str, ...],
    slots: dict,
    decay: float,
    scale: float,
    order: int = 8,
) -> Design:
    """Build a stable convolution with irregular spacing and equal event weights."""
    if (
        not rows
        or set(slots) != set(names)
        or len(names) != len(slots)
        or not np.isfinite([decay, scale]).all()
        or scale <= 0
        or decay < 0
        or order < 1
    ):
        raise ValueError("Invalid decay, scale or input inventory")
    grid, w = np.polynomial.legendre.leggauss(order)
    f = (grid + 1) / 2
    data, ends, weights, kernel, carry = [], [], [], [], []
    for row in rows:
        t = np.asarray(row["time"], dtype=float)
        u = np.array([row["inputs"][k] for k in names], dtype=float)
        if (
            t.ndim != 1
            or len(t) < 2
            or u.shape != (len(names), len(t))
            or not (
                np.isfinite(u).all() and np.isfinite(t).all() and np.all(np.diff(t) > 0)
            )
        ):
            raise ValueError("Input schedules must be finite and strictly ordered")
        h = np.diff(t)[:, None]
        data.append(
            (u[:, :-1, None] + np.diff(u, axis=1)[:, :, None] * f).reshape(
                len(names), -1
            )
        )
        ends.append(u)
        weights.append(np.full(len(h), 1 / (scale * np.sqrt(len(h) * len(rows)))))
        kernel.append((h / 2) * w * np.exp(-decay * h * (1 - f)))
        carry.append(np.exp(-decay * (t[1:] - t[0])))
    # Check rate domains at knots too. Only Gauss nodes enter the integral.
    raw = np.column_stack(data + ends)
    coords = {}
    for k, x in zip(names, raw, strict=True):
        c, s = slots[k]["center"], slots[k]["scale"]
        if not np.isfinite([c, s]).all() or s <= 0:
            raise ValueError("Invalid coordinate normalization")
        coords[k] = np.tanh((x - c) / s)
    return Design(
        names, raw, coords, np.vstack(kernel), tuple(carry), np.concatenate(weights)
    )


def rate(term: dict, coordinates: dict) -> np.ndarray:
    """Decode a selected term without concatenating untrusted code or channel names."""
    x, y = (coordinates[name] for name in term["arguments"])
    sx, sy = term["scales"]
    shape = compile_form(term["family"])
    return shape.values(sx * x, sy * y, term["theta"]) - term.get("center", 0.0)
