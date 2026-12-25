"""A prospective stress test of a known-noise assessment, using exact held flows.

Evaluators receive labels and noiseless differences only after a decision lock.
Model construction receives a single anonymous packet, with no family names.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

FAMILIES = ("cascade", "two_rates", "turnover", "cross_gate", "rotation", "integral")
REGIMES = ("pulse", "mixed", "small_gain", "small_command", "step", "unexcited", "tied")
CLASSES = ("N", "C", "H")
REPS = 8
SEED = 17831542731098403
GAINS = {"small_gain": (0.012, 0.045), "mixed": (0.07, 0.27)}


def _lowpass(drive: np.ndarray, h) -> np.ndarray:
    out = np.zeros_like(drive)
    a = np.broadcast_to(-np.expm1(-np.asarray(h)), drive.shape)
    for j in range(drive.shape[1] - 1):
        out[:, j + 1] = out[:, j] + a[:, j] * (drive[:, j] - out[:, j])
    return out


def response(family: str, u: np.ndarray, v: np.ndarray, h: float) -> tuple:
    """Instantaneous law and a response retaining history, in parallel."""
    command = np.arcsinh(u) * (1 + 0.24 * np.tanh(v))
    if family == "cascade":
        fast = _lowpass(command, h)
        slow = np.zeros_like(u)
        for j in range(u.shape[1] - 1):
            delta = h * (fast[:, j] - command[:, j])
            slow[:, j + 1] = command[:, j] + np.exp(-h) * (
                slow[:, j] - command[:, j] + delta
            )
        return command, slow
    if family == "two_rates":
        law = u / (0.65 + u * u)
        return law, 1.75 * (_lowpass(law, 2 * h) - _lowpass(law, 0.38 * h))
    if family == "turnover":
        law = np.log1p(3 * u**2)
        state = _lowpass(law, h * (0.6 + 0.55 * np.abs(v) + u**2))
        return law, np.tanh(1.3 * state)
    if family == "cross_gate":
        slow = _lowpass(v, 0.45 * h)
        gain = 0.9 + 0.45 * np.sin(2.7 * slow)
        law = np.sin(1.65 * u)
        return law * gain, (0.2 * law + 0.8 * _lowpass(law, h)) * gain
    if family == "rotation":
        # z' = (-0.3 + i omega) r (z - command). V changes the angular rate.
        z = np.zeros_like(u, dtype=complex)
        for j in range(u.shape[1] - 1):
            rate = h * (-0.3 + 1j * (1.5 + 0.45 * np.tanh(v[:, j])))
            z[:, j + 1] = command[:, j] + (z[:, j] - command[:, j]) * np.exp(rate)
        return command, z.real
    if family == "integral":
        drive = np.tanh(2 * u) * np.sqrt(1 + 0.5 * v * v)
        value = np.cumsum(drive[:, :-1] * h, axis=1)
        return drive, np.column_stack([np.zeros(len(u)), np.arctan(value)])
    raise ValueError("Unknown simulation family")


def schedules(rng, regime: str, train: bool, n: int, count: int, roles: list[int]):
    """Within each pair only the query changes, except in the tied control."""
    x = np.zeros((2 * count, len(roles), n + 1))
    u, v, *_ = roles
    for i in range(count):
        pair = x[2 * i : 2 * i + 2]
        for j in roles[1:]:
            levels = rng.uniform(-1.35, 1.35, size=4)
            if regime == "unexcited" and j == v:
                levels = -np.abs(levels)
            pair[:, j, 1:] = levels[(np.arange(n) * 4) // n]
        first = int(rng.integers(2, n // 3 + 1))
        last = int(rng.integers(n // 2, 3 * n // 4 + 1))
        if not train and regime == "step":
            last = n + 1
        if train and i % 4 == 3:
            last = n + 1
        level = rng.choice([-1, 1]) * rng.uniform(0.4, 1.4)
        if not train and regime == "small_command":
            level *= 0.055
        pair[1, u, first:last] = level
        if regime == "mixed" and i % 2 == 0:
            pair[1, u, last + 1 : n] = -0.8 * level
        if regime == "tied":
            pair[:, v] = pair[:, u]
    return x


def known_sizes(x: np.ndarray, y: np.ndarray, query: int) -> tuple:
    """Independently score pair differences, without calling the tested geometry."""
    n = len(y) // 2
    if x.shape[0] != 2 * n or y.shape != (2 * n, x.shape[-1]):
        raise ValueError("Invalid pairs")
    rest = np.delete(x, query, axis=1)
    matched = np.logical_and.accumulate((rest[::2] == rest[1::2]).all(axis=1), axis=1)
    now = x[::2, query] != x[1::2, query]
    same = ~now & np.logical_or.accumulate(now, axis=1)
    gap = y[1::2] - y[::2]

    def block(mask):
        z = gap[mask & matched]
        return [len(z), float(np.sqrt(np.mean(z**2))) if z.size else None]

    return block(now), block(same)


@dataclass(frozen=True)
class Draw:
    identifier: str
    public: dict
    outcomes: dict
    truth: dict


def _measure(y: np.ndarray, rng, sd: float):
    obs = y.copy()
    obs[:, 1:] += rng.normal(scale=sd, size=obs[:, 1:].shape)
    return obs


def block(seed: int, family: str, regime: str):
    """Three members share a design and nuisance system, with independent errors."""
    if family not in FAMILIES or regime not in REGIMES:
        raise ValueError("Invalid experiment")
    params, names, schedules_a, schedules_b, *errors = [
        np.random.default_rng(k) for k in np.random.SeedSequence(seed).spawn(10)
    ]
    key = names.bytes(12).hex()
    roles = params.permutation(int(params.integers(2, 5))).tolist()
    u, v, *others = roles
    n = int(params.choice([19, 23, 27, 31]))
    period = float(params.uniform(0.5, 3.5))
    start = float(params.uniform(-3, 3))
    sd = float(params.uniform(0.05, 0.15))
    h = float(params.uniform(3.5, 12.5)) / n
    gain = float(
        params.choice([-1, 1]) * params.uniform(*GAINS.get(regime, (0.35, 0.62)))
    )
    a = schedules(schedules_a, regime, True, n, int(params.integers(5, 10)), roles)
    b = schedules(schedules_b, regime, False, n, 8, roles)
    merged = np.concatenate([a, b])
    nuisance = merged[:, v]
    query = merged[:, u]
    if regime == "unexcited":
        query = query * np.maximum(nuisance, 0)
    background = nuisance + 0.4 * merged[:, others].sum(axis=1)
    shared = start + 0.12 * background + 0.15 * _lowpass(np.tanh(background), 0.7 * h)
    c, z = response(family, query, nuisance, h)
    za, zb = schedules_a.permutation(len(a)), schedules_b.permutation(len(b))
    for i, term in enumerate([np.zeros_like(c), c, z]):
        values = shared + gain * term
        if not np.isfinite(values).all() or not np.all(values[:, 0] == start):
            raise ArithmeticError("Nonfinite response or inconsistent preparation")
        fit, assess = values[: len(a)], values[len(a) :]
        y = _measure(fit, errors[2 * i], sd)
        w = _measure(assess, errors[2 * i + 1], sd)
        current, past = known_sizes(b, assess, u)
        if (i == 0 and current[1]) or (i < 2 and past[1]):
            raise ValueError("Class counterexample")
        yield Draw(
            names.bytes(12).hex(),
            {
                "time": np.linspace(0, period, n + 1).tolist(),
                "sd": sd,
                "query": u,
                "a": {"x": a[za].tolist(), "y": y[za].tolist()},
                "b": {"x": b[zb].tolist()},
            },
            {"y": w[zb].tolist()},
            {
                "block": key,
                "family": family,
                "regime": regime,
                "class": CLASSES[i],
                "x": current,
                "z": past,
                "sd": sd,
            },
        )


def draws(seed: int = SEED, reps: int = REPS):
    rng = np.random.default_rng(seed)
    for f, s, _ in product(FAMILIES, REGIMES, range(reps)):
        yield from block(int.from_bytes(rng.bytes(16), "little"), f, s)
