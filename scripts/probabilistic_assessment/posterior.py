"""A conditional prior on experimental contrasts, with explicit lack of excitation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logsumexp, softmax

from scripts.formal_evaluation import identity as ids

from . import magnitudes

# These are common prior choices, not settings tuned per equation or design.
MULTIPLIERS = np.array((0.125, 0.5, 1.0, 2.0, 8.0))
ODDS = np.array(list(product((0.5, 2.0), repeat=3)))
REFERENCE = 0.1
FRACTION = 0.5
SIZE_SENSITIVITY = (0.25, 1.0, 4.0)
SILENCE = (0.0, REFERENCE, 0.25)


@dataclass(frozen=True)
class Prior:
    """Scale and threshold are distinct, both in original output units."""

    masses: tuple[float, float, float]
    scale: float
    delta: float

    def __post_init__(self):
        finite = (self.scale, self.delta, *self.masses)
        if any(type(x) not in (float, int) or not 0 < x < math.inf for x in finite):
            raise ValueError("Specify positive prior masses, scale and delta")
        if len(self.masses) != 3 or abs(sum(self.masses) - 1) > 1e-10:
            raise ValueError("Expected three prior masses summing to one")

    @classmethod
    def read(cls, value: dict) -> Prior:
        ids.exact(value, {"masses", "scale", "delta"})
        if not isinstance(value["masses"], list):
            raise ValueError("Supply probabilities ordered N, C, H")
        return cls(tuple(value["masses"]), value["scale"], value["delta"])


@dataclass(frozen=True)
class Energy:
    """Total squared comparison length and squared projections on frozen directions."""

    n: int
    norm2: float
    projected: np.ndarray

    @classmethod
    def measure(cls, data: np.ndarray, axes: np.ndarray) -> Energy:
        if (
            data.ndim != 1
            or axes.ndim != 2
            or axes.shape[1] != len(data)
            or not np.isfinite(data).all()
            or not np.isfinite(axes).all()
            or not np.allclose(np.linalg.norm(axes, axis=1), 1.0, rtol=1e-9, atol=1e-9)
        ):
            raise ValueError("Invalid comparisons or unnormalized graph direction")
        return cls(len(data), float(data @ data), (axes @ data) ** 2)


@dataclass(frozen=True)
class Factor:
    """Active vs zero log Bayes factor, conditional tail and silence probability."""

    log_bf: float
    tail: float
    silent: float


@dataclass(frozen=True)
class Slab:
    """One scale mixture in a subspace or an equal mixture over directions."""

    log_bf: float
    tail: float

    @classmethod
    def integrate(
        cls, energy: np.ndarray, k: int, n: int, sd: float, scale: float, delta: float
    ) -> Slab:
        """Integrate a rank-k normal prior, including its posterior radial tail."""
        variance = (scale / sd * MULTIPLIERS) ** 2 * (n / (2 * k))
        shrink = variance / (1.0 + variance)
        power = energy[:, None]
        scores = 0.5 * (shrink * power - k * np.log1p(variance))
        tail = magnitudes.tails(k, shrink, power, (delta / sd) ** 2 * n / 2)
        if not np.isfinite(scores).all() or not tail.size:
            raise ArithmeticError("Unresolved evidence integral")
        return cls(
            float(logsumexp(scores) - math.log(scores.size)),
            float(np.sum(softmax(scores) * tail)),
        )


def mixture(slabs: list[Slab], weights: list[float], silent: float) -> Factor:
    """An active mechanism can have zero effect on the supplied schedules."""
    if not 0 <= silent <= 1 or not math.isclose(sum(weights), 1):
        raise ValueError("Invalid mixing fractions")
    components = [Slab(0.0, 0.0), *slabs]
    probs = np.array([silent, *((1 - silent) * w for w in weights)])
    if np.any(probs < 0):
        raise ValueError("Negative weight")
    logs = np.full(len(probs), -np.inf)
    np.log(probs, out=logs, where=probs > 0)
    logs += [s.log_bf for s in components]
    post = softmax(logs)
    tail = post @ [s.tail for s in components]
    return Factor(float(logsumexp(logs)), float(np.clip(tail, 0, 1)), float(post[0]))


def components(e: Energy, sd: float, scale: float, delta: float) -> list[Slab]:
    """An isotropic component can explain effects missed by every fitted graph."""
    if not e.n:
        return []
    if e.norm2 > 1e8:
        raise ArithmeticError("Outside supported probability calculation range")
    total = Slab.integrate(np.array([e.norm2]), e.n, e.n, sd, scale, delta)
    if not e.projected.size:
        return [total]
    return [total, Slab.integrate(e.projected, 1, e.n, sd, scale, delta)]


def combine(slabs: list[Slab], silent: float, graph_fraction: float) -> Factor:
    if not slabs:
        return Factor(0.0, 0.0, silent)
    if len(slabs) == 1:
        return mixture(slabs, [1.0], silent)
    return mixture(slabs, [1 - graph_fraction, graph_fraction], silent)


def update(
    priors: np.ndarray, x: Factor, z: Factor, *, training: tuple[float, float] = (0, 0)
) -> np.ndarray:
    """N has neither block, C activates X, H permits both X and Z."""
    a, b = x.log_bf + training[0], z.log_bf + training[1]
    scores = np.log(priors) + np.array([0.0, a, a + b])
    p = softmax(scores, axis=-1)
    active = p[..., 1] + p[..., 2]
    history = p[..., 2] * z.tail
    material = active * x.tail + (1.0 - x.tail) * history
    return np.clip(
        np.concatenate([p, np.stack((active, material, history), axis=-1)], axis=-1),
        0.0,
        1.0,
    )


KEYS = ("none", "current_only", "history", "effect", "material", "material_history")


def named(v: np.ndarray, x: Energy, z: Energy) -> dict:
    """Avoid reporting an unsupported history split or evidence with no variation."""
    values = dict(zip(KEYS, v.tolist(), strict=True))
    if not x.n and not z.n:
        return dict.fromkeys(KEYS)
    if not z.n:
        for key in ("history", "current_only", "material_history"):
            values[key] = None
    return values


def assess(
    x: Energy,
    z: Energy,
    sd: float,
    prior: Prior,
    *,
    training: tuple[float, float] | None = None,
) -> dict:
    """Point prior and exact extrema over a declared finite set of alternatives."""
    if not (0 < sd < math.inf) or not all(
        1e-10 <= a / sd <= 1e8 for a in (prior.delta, prior.scale)
    ):
        raise ValueError("Unsupported ratios of scientific units to measurement SD")
    masses = np.array(prior.masses)
    weighted = ODDS * masses
    cases = []
    out = {}
    for scale in SIZE_SENSITIVITY:
        sx, sz = (components(e, sd, prior.scale * scale, prior.delta) for e in (x, z))
        for silent in SILENCE:
            for fraction in (0.0, FRACTION):
                a, b = (combine(s, silent, fraction) for s in (sx, sz))
                cases.append(update(weighted, a, b))
                if scale == 1.0 and silent == REFERENCE:
                    v = named(update(masses, a, b), x, z)
                    if fraction == 0:
                        out["spherical"] = v
                    else:
                        out["central"] = v
                        if training is not None:
                            out["with_training"] = named(
                                update(masses, a, b, training=training), x, z
                            )
                        out["log_factors"] = [
                            a.log_bf if x.n else None,
                            b.log_bf if z.n else None,
                        ]
                        out["silent_given_active_block"] = [
                            a.silent if x.n else None,
                            b.silent if z.n else None,
                        ]
    pool = np.concatenate(cases)
    out["sensitivity"] = {
        "low": named(pool.min(axis=0), x, z),
        "high": named(pool.max(axis=0), x, z),
    }
    return out
