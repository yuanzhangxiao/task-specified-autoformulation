"""Evaluator-owned matched systems. No proposal or search code imports these laws."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from scripts.equal_expansion import panel

SEED, TRAIN, FRESH = 6219137, 7219000, 8219000
N_BLOCKS = 24
GROUPS = ("weights", "composition", "operation")
FAMILIES = ("sin({})", "tanh({})", "exp(-({})**2)")
PRIMITIVES = ("atan({})", "asinh({})", "(1+({})**2)**(-C)")
COMPOSITIONS = ("tanh(X+Y)", "tanh(X-Y)", "tanh(X*Y)", "X/(1+Y**2)")


@dataclass(frozen=True)
class Law:
    block: int
    group: str
    outer: int
    inner: int
    a: float
    b: float
    power: float
    gain: float = 1.0

    def form(self) -> str:
        """The symbolic control for the evaluator after training has ended."""
        base = PRIMITIVES if self.group == "operation" else FAMILIES
        part = (
            "X" if self.group != "composition" else "(" + COMPOSITIONS[self.inner] + ")"
        )
        return base[self.outer].format("A*" + part + "+B*Y")

    def parameters(self) -> list[float]:
        if self.group == "operation" and self.outer == 2:
            return [self.a, self.b, self.power]
        return [self.a, self.b]

    def raw(self, x, y):
        """Implement the synthetic effect separately from the proposal interpreter."""
        w = x
        if self.group == "composition":
            w = (np.tanh(x + y), np.tanh(x - y), np.tanh(x * y), x / (1 + y * y))[
                self.inner
            ]
        z = self.a * w + self.b * y
        if self.group == "operation":
            return (np.arctan(z), np.arcsinh(z), np.power(1 + z * z, -self.power))[
                self.outer
            ]
        return (np.sin(z), np.tanh(z), np.exp(-z * z))[self.outer]

    def value(self, x, y):
        return self.gain * (self.raw(x, y) - self.raw(0.0, 0.0))


@lru_cache(maxsize=1)
def draw() -> tuple[Law, ...]:
    """Balance the templates before the forecasts. No outcome-based sampling."""
    rng = np.random.default_rng(SEED)
    x, y = np.tanh(rng.uniform(-1, 1, (2, 4096)))
    third = rng.permutation(np.arange(N_BLOCKS) % 3)
    laws = []
    directions = []
    for i in range(N_BLOCKS):
        a, b = rng.uniform(0.9, 4.5, 2).tolist()
        if i % 2:
            b = -b
        p = float(rng.uniform(0.2, 0.95))
        for group in GROUPS:
            outer = int(third[i]) if group == "operation" else i % 3
            inner = (i // 3) % 4 if group == "composition" else -1
            law = Law(i, group, outer, inner, a, b, p)
            raw = law.value(x, y)
            rms = float(np.sqrt(np.mean(raw**2)))
            if (
                rms < 1e-6
                or not np.isfinite(rms)
                or np.std(raw - law.value(x, 0.0) - law.value(0.0, y)) < 1e-6
            ):
                raise ArithmeticError("Degenerate synthetic equation")
            directions.append(raw / np.linalg.norm(raw))
            laws.append(replace(law, gain=0.5 / rms))
    v = np.array(directions)
    if np.max(np.abs(v @ v.T - np.eye(len(v)))) > 1 - 1e-10:
        raise ArithmeticError("Repeated equation")
    return tuple(laws)


def simulate(i: int, *, forecast: bool = False, order: int = 32) -> list[dict]:
    law = draw()[i]
    return panel.simulate(
        law, (FRESH if forecast else TRAIN) + law.block, 24 if forecast else 10, order
    )
