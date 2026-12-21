"""Simulation side of the blind experiment. No fitting policy imports this file."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from scripts.curve_families import arity, grammar, positive, search
from scripts.interaction_evidence import challenge, transfer

SEED = 6122191
GROUPS = ("direction", "composition", "outside")
PER_GROUP = 24
N = PER_GROUP * len(GROUPS)
TRAIN = 7122000
FRESH = 8122000
TRANSFORMS = {
    "identity": ("{}", lambda x: x),
    "square": ("({})**2", np.square),
    "sin": ("sin({})", np.sin),
    "tanh": ("tanh({})", np.tanh),
    "sigmoid": ("sigmoid({})", lambda x: 0.5 + 0.5 * np.tanh(x / 2)),
    "gaussian": ("exp(-({})**2)", lambda x: np.exp(-np.square(x))),
}
OUTSIDE = ("atan", "asinh", "envelope")
BINARY = {"+": np.add, "-": np.subtract, "*": np.multiply}


@dataclass(frozen=True)
class Law:
    """An evaluator-owned function. Its analytic label is for reporting only."""

    group: str
    scale: int
    outer: str
    left: str = "identity"
    right: str = "identity"
    op: str = "+"
    a: int = 1
    b: int = 1
    divisor: int = 1
    power: float = 0.0
    gain: float = 1.0

    def _raw(self, x, y):
        lhs = self.a * TRANSFORMS[self.left][1](x)
        rhs = self.b * TRANSFORMS[self.right][1](y)
        z = BINARY[self.op](lhs, rhs) / self.divisor
        if self.outer == "atan":
            return np.arctan(z)
        if self.outer == "asinh":
            return np.arcsinh(z)
        if self.outer == "envelope":
            return np.power(1 + z * z, -self.power)
        return TRANSFORMS[self.outer][1](z)

    def value(self, x, y, scale: int | None = None):
        """Ground truth on dimensionless coordinates before applying scale."""
        s = self.scale if scale is None else scale
        return self.gain * (self._raw(s * x, s * y) - self._raw(0.0, 0.0))

    def label(self) -> str:
        def part(key, coeff, field):
            value = TRANSFORMS[key][0].format(field)
            return value if coeff == 1 else f"{coeff}*{value}"

        inner = part(self.left, self.a, "X") + self.op + part(self.right, self.b, "Y")
        if self.divisor != 1:
            inner = f"({inner})/{self.divisor}"
        if self.outer == "envelope":
            return f"(1+({inner})**2)**(-{self.power})"
        if self.outer in OUTSIDE:
            return f"{self.outer}({inner})"
        return TRANSFORMS[self.outer][0].format(inner)


def _sample(rng: np.random.Generator, group: str, scale: int) -> Law:
    def choice(values):
        return str(rng.choice(values))

    if group == "direction":
        a, b, divisor = rng.integers(1, 4, size=3).tolist()
        return Law(
            group,
            scale,
            choice(("sin", "tanh", "sigmoid", "gaussian")),
            op=choice(("+", "-")),
            a=a,
            b=b,
            divisor=divisor,
        )
    left, right = (choice(tuple(TRANSFORMS)) for _ in range(2))
    op = choice(tuple(BINARY))
    if group == "composition":
        return Law(group, scale, choice(tuple(TRANSFORMS)), left, right, op)
    return Law(
        group,
        scale,
        choice(OUTSIDE),
        left,
        right,
        op,
        power=float(rng.uniform(0.15, 1.4)),
    )


def _unit(rows: np.ndarray) -> np.ndarray:
    scale = np.linalg.norm(rows, axis=1)
    keep = scale > 1e-12
    return rows[keep] / scale[keep, None]


def previous() -> np.ndarray:
    """Normalized wide terms and previous control effects, including exchanges."""
    sources = {k: {"text": k} for k in ("u", "v")}
    forms = (
        *search.families("wide", 0),
        *positive.SUPPLIED,
        *(transfer.formula(i) for i in range(transfer.N)),
        *challenge.draw(),
    )
    return _unit(
        arity._probes(list(sources), list(search.menu(sources, forms).values()))
    )


def coordinates() -> np.ndarray:
    """Same data-independent coordinates as arity._probes."""
    return np.random.default_rng(20261221).uniform(-1, 1, (2, 192))


@lru_cache(maxsize=1)
def draw() -> tuple[Law, ...]:
    """Reject by syntax and probe geometry only, before observing any schedules."""
    rng = np.random.default_rng(SEED)
    x, y = coordinates()
    p, q = np.tanh(np.random.default_rng(SEED + 2).uniform(-1, 1, (2, 2048)))
    prior = previous()
    chosen = []
    for group in GROUPS:
        count = 0
        for _ in range(10000):
            law = _sample(rng, group, (1, 3)[count % 2])
            if group != "outside":
                try:
                    grammar.bind(
                        grammar.compile_shape(law.label()), law.scale, "u", "v"
                    )
                except ValueError:
                    continue
            z = law.value(x, y)
            norm = np.linalg.norm(z)
            mixed = z - law.value(x, 0.0) - law.value(0.0, y)
            rms = float(np.sqrt(np.mean(law.value(p, q) ** 2)))
            if (
                not np.isfinite([rms, norm]).all()
                or rms < 1e-6
                or norm < 1e-9
                or np.linalg.norm(mixed) < 1e-7 * norm
                or np.any(np.abs(prior @ (z / norm)) > 1 - 1e-10)
            ):
                continue
            chosen.append(replace(law, gain=0.5 / rms))
            variations = np.stack(
                [
                    law.value(u, v, s)
                    for u, v in ((x, y), (y, x))
                    for s in grammar.SCALES
                ]
            )
            prior = np.vstack([prior, _unit(variations)])
            count += 1
            if count == PER_GROUP:
                break
        else:
            raise RuntimeError("Could not generate the prespecified panel")
    return tuple(chosen)


def _response(law: Law, row: dict, order: int) -> np.ndarray:
    """Integrate the omitted forcing independently of the candidate RK4 solver."""
    t = np.asarray(row["time"])
    dt = np.diff(t)[:, None]
    grid, weight = np.polynomial.legendre.leggauss(order)
    f = (grid + 1) / 2

    def interpolate(signal):
        a = np.asarray(signal)
        return np.tanh(a[:-1, None] + np.diff(a)[:, None] * f)

    values = law.value(*(interpolate(row["inputs"][k]) for k in ("u", "v")))
    kernel = np.exp(-positive.RATE * dt * (1 - f))
    increments = (dt[:, 0] / 2) * ((values * kernel) @ weight)
    out = np.zeros_like(t)
    for j, h in enumerate(np.diff(t)):
        out[j + 1] = np.exp(-positive.RATE * h) * out[j] + increments[j]
    return out


def simulate(law: Law, seed: int, count: int, order: int = 32) -> list[dict]:
    """Return measured rows only, without a task identifier or law metadata."""
    rows, _ = positive.simulate("linear", seed, count)
    for row in rows:
        y = np.asarray(row["targets"]["y"]) + _response(law, row, order)
        if not np.isfinite(y).all():
            raise ArithmeticError("Nonfinite simulated event")
        row["targets"]["y"] = y.tolist()
    return rows
