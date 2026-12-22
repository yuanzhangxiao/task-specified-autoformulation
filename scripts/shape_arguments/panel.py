"""Synthetic evaluator. Keep generating functions outside all selection code."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from scripts.equal_expansion import panel as generator

SEED, TRAIN, FRESH = 6221122, 7221122, 8221122
GROUPS = ("sum", "polynomial", "ratio", "nested")
OPERATIONS = (
    "sin(T)",
    "tanh(T)",
    "exp(-T**2)",
    "cos(T)",
    "atan(T)",
    "asinh(T)",
    "log(1+T**2)",
    "1/sqrt(1+T**2)",
)
POLYNOMIALS = ("A*X*Y", "A*X**2+B*Y**2", "A*X+B*Y+C*X*Y")
NESTED = (
    "A*tanh(X+Y)+B*Y",
    "A*tanh(X-Y)+B*Y",
    "A*tanh(X*Y)+B*Y",
    "A*sin(X*Y)+B*X",
)
N_BLOCKS = 3 * len(OPERATIONS)
N = N_BLOCKS * len(GROUPS)


@dataclass(frozen=True)
class Law:
    """One synthetic response with a symbolic representation for later auditing."""

    block: int
    group: str
    outer: int
    order: int
    reverse: bool
    inner: int
    a: float
    b: float
    c: float
    gain: float = 1.0

    def operation(self) -> str:
        return OPERATIONS[self.outer]

    def argument(self) -> str:
        if self.group == "sum":
            return "A*X+B*Y"
        if self.group == "polynomial":
            return POLYNOMIALS[self.order]
        if self.group == "ratio":
            return "A*Y/(1+B**2*X**2)" if self.reverse else "A*X/(1+B**2*Y**2)"
        if self.group == "nested":
            return NESTED[self.inner]
        raise ValueError("Unknown synthetic group")

    def form(self) -> str:
        return self.operation().replace("T", "(" + self.argument() + ")")

    def parameters(self) -> list[float]:
        expr = self.argument()
        return [
            v for k, v in zip("ABC", (self.a, self.b, self.c), strict=True) if k in expr
        ]

    def raw(self, x, y):
        """Independent implementation, separate from the fitted tree evaluator."""
        a, b, c = self.a, self.b, self.c
        if self.group == "sum":
            t = a * x + b * y
        elif self.group == "polynomial":
            t = (a * x * y, a * x * x + b * y * y, a * x + b * y + c * x * y)[
                self.order
            ]
        elif self.group == "ratio":
            u, v = (y, x) if self.reverse else (x, y)
            t = a * u / (1 + (b * v) ** 2)
        elif self.group == "nested":
            t = (
                a * np.tanh(x + y) + b * y,
                a * np.tanh(x - y) + b * y,
                a * np.tanh(x * y) + b * y,
                a * np.sin(x * y) + b * x,
            )[self.inner]
        else:
            raise ValueError("Unknown synthetic group")
        f = (
            np.sin,
            np.tanh,
            lambda v: np.exp(-v * v),
            np.cos,
            np.arctan,
            np.arcsinh,
            lambda v: np.log1p(v * v),
            lambda v: 1 / np.sqrt(1 + v * v),
        )
        return f[self.outer](t)

    def value(self, x, y):
        return self.gain * (self.raw(x, y) - self.raw(0.0, 0.0))


@lru_cache(maxsize=1)
def draw() -> tuple[Law, ...]:
    """Balance operation and polynomial types without inspecting training outcomes."""
    rng = np.random.default_rng(SEED)
    x, y = np.tanh(rng.uniform(-1, 1, (2, 4096)))
    laws, directions = [], []
    for i, k in enumerate(rng.permutation(N_BLOCKS).tolist()):
        outer, order = divmod(k, 3)
        a, b, c = rng.uniform(1.3, 4.0, 3).tolist()
        b *= -1 if i % 2 else 1
        c *= -1 if i % 4 < 2 else 1
        for group in rng.permutation(GROUPS).tolist():
            law = Law(i, group, outer, order, bool(k % 2), k % 4, a, b, c)
            raw = law.value(x, y)
            rms = float(np.sqrt(np.mean(raw**2)))
            mixed = raw - law.value(x, 0.0) - law.value(0.0, y)
            if not np.isfinite(rms) or rms < 1e-6 or np.std(mixed) < 1e-6:
                raise ArithmeticError("Degenerate synthetic equation")
            directions.append(raw / np.linalg.norm(raw))
            laws.append(replace(law, gain=0.5 / rms))
    v = np.array(directions)
    if np.max(np.abs(v @ v.T - np.eye(len(v)))) > 1 - 1e-10:
        raise ArithmeticError("Repeated equation")
    return tuple(laws)


def simulate(i: int, *, forecast: bool = False, order: int = 32) -> list[dict]:
    """Provide measured events alone, with schedules shared within a block."""
    law = draw()[i]
    return generator.simulate(
        law, (FRESH if forecast else TRAIN) + law.block, 24 if forecast else 10, order
    )
