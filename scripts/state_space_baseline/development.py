"""Invented data on which the baseline's settings were fixed. No benchmark content.

    python -m scripts.state_space_baseline.development --output NEW.csv --workers 6

Five made-up systems have the size of a benchmark packet, 16 events of 601 samples, and
the usual schedules. Each has a known number of hidden states:

* ``duffing``: position of a hardening spring under a force; its velocity is hidden.
* ``store``: a positive output drained by a buffer that slowly follows it.
* ``adapter``: an algebraic output that jumps with a command over two decades and is
  brought back by a hidden integrator.
* ``burst``: one transient that grows, uses up a hidden source and dies out.
* ``twins``: two outputs that compete, each with a slow hidden brake, and two commands.

The output lists, for each latent size, the mean error of whole held-out events. Starts
are chosen by training loss, as in a real run.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.state_space_baseline.training import (
    Events,
    Settings,
    errors,
    fit,
    rollout,
)

TIME = np.arange(601) / 10.0
KNOT = np.arange(601)
STEPS = 8  # Runge-Kutta steps per knot interval of the generator
HIDDEN = {"duffing": 1, "store": 1, "adapter": 1, "burst": 1, "twins": 2}


def _window(start: float, stop: float = np.inf) -> np.ndarray:
    return ((start <= TIME) & (stop > TIME)).astype(float)


def _level(*parts: tuple[int, int, float]) -> np.ndarray:
    return sum((v * ((a <= KNOT) & (b > KNOT)) for a, b, v in parts), 0.0 * KNOT)


def _template() -> list[tuple[np.ndarray, float]]:
    """Commands in amplitude units with the shift of the observed start."""
    wave = [0.8 * np.sin(2 * np.pi * TIME / p) for p in (8, 16, 32)]
    chirp = TIME / 32 + 0.5 * (1 / 8 - 1 / 32) * TIME**2 / 60
    commands = [
        0 * TIME,
        *(a * _window(8, 12) for a in (-1, -0.5, 0.5, 1)),
        *(a * _window(8) for a in (-0.75, 0.5, 1)),
        *wave,
        0.8 * np.sin(2 * np.pi * chirp),
        _window(8, 12) - 0.7 * _window(32, 36),
        -_window(15, 20) + 0.8 * _window(42, 48),
    ]
    return [(c, 0.0) for c in commands] + [(0 * TIME, 0.5), (0 * TIME, -0.5)]


def _solve(rhs: Callable, start: np.ndarray, u: np.ndarray) -> np.ndarray:
    """States (states, events, knots) for inputs (events, inputs, knots)."""
    x, out, h = np.array(start, float), [np.array(start, float)], 0.1 / STEPS
    for i in range(len(TIME) - 1):
        left, change = u[:, :, i], (u[:, :, i + 1] - u[:, :, i]) / STEPS
        for j in range(STEPS):
            a, b, c = ((left + (j + s) * change).T for s in (0.0, 0.5, 1.0))
            k1 = rhs(x, a)
            k2 = rhs(x + h / 2 * k1, b)
            k3 = rhs(x + h / 2 * k2, b)
            k4 = rhs(x + h * k3, c)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(x)
    return np.stack(out, axis=-1)


def _root(f: Callable, low: float, high: float) -> float:
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if f(low) * f(middle) > 0 else (low, middle)
    return (low + high) / 2


def _duffing():
    parts = _template()
    u = np.stack([0.4 + 0.8 * c for c, _ in parts])[:, None]
    shift = np.array([d for _, d in parts])
    rest = _root(lambda x: x + 0.8 * x**3 - 0.4, 0, 1)

    def rhs(x, v):
        return np.stack([x[1], v[0] - 0.5 * x[1] - x[0] - 0.8 * x[0] ** 3])

    return u, _solve(rhs, [rest + 0.5 * shift, 0 * shift], u)[:1], ("unspecified",)


def _store():
    parts = _template()
    u = np.stack([1.0 + 0.6 * c for c, _ in parts])[:, None]
    shift = np.array([d for _, d in parts])
    rest = _root(lambda y: 1.0 - 1.2 * y * y / (0.5 + y), 0.1, 5)

    def rhs(x, v):
        drain = 1.2 * x[0] * x[1] / (0.5 + x[0])
        return np.stack([v[0] - drain, 0.25 * (x[0] - x[1])])

    start = [rest * (1 + 0.5 * shift), rest + 0 * shift]
    return u, _solve(rhs, start, u)[:1], ("positive",)


def _adapter():
    late, on = np.clip(KNOT - 150, 0, 300), KNOT >= 20
    slow = [np.sin(2 * np.pi * f * np.clip(KNOT - 150, 0, None)) for f in (0.005, 0.01)]
    commands = [
        0.0 * KNOT,
        *(_level((60, 999, v)) for v in (1, 3, 8, 30, 150)),
        _level((60, 120, 60)),
        _level((60, 90, 8)),
        _level((60, 240, 10), (240, 999, 70)),
        _level((60, 360, 150)),
        *(on * b * np.exp(r * late) for b, r in ((10, 0.004), (10, 0.008))),
        on * 150 * np.exp(-0.005 * late),
        *(on * 40 * np.exp(0.3 * s) for s in slow),
        _level((60, 120, 30), (300, 360, 30)),
    ]
    u = np.stack(commands)[:, None]

    def output(v, m):
        return 0.9 / (1 + np.exp(2.0 * np.log(1 + v / 6) - m))

    def rhs(m, v):
        return 0.25 * (0.5 - output(v, m)) * (1 + 0.3 * m)

    m = _solve(rhs, np.full((1, 16), np.log(0.5 / 0.4)), u)
    return u, output(u.transpose(1, 0, 2), m), ("positive",)


def _burst():
    commands = [c for c, d in _template() if not d]
    commands += [-0.8 * _window(4, 16), 0.8 * _window(24)]
    u = np.stack([1 + 0.5 * c for c in commands])[:, None]

    def rhs(x, v):
        growth = 1.1 * v[0] * x[1] * x[0] / (1 + 4 * x[0])
        return np.stack([growth - 0.7 * x[0], -growth])

    start = np.repeat([[0.004], [1.0]], 16, axis=1)
    return u, _solve(rhs, start, u)[:1], ("nonnegative",)


def _twins():
    rest, step, wave = 0 * TIME, _window(8), np.sin(2 * np.pi * TIME / 16)
    pairs = [
        (rest, rest),
        (step, rest),
        (-0.75 * step, rest),
        (rest, step),
        (rest, -0.75 * step),
        (0.5 * step, 0.5 * step),
        (0.75 * step, -0.75 * step),
        (_window(24, 36), rest),
        (rest, -_window(24, 36)),
        (_window(24, 36), step),
        (-0.75 * step, -_window(24, 36)),
        (0.8 * wave, rest),
        (rest, 0.8 * np.sin(2 * np.pi * TIME / 32)),
        (_window(8, 20), _window(32, 44)),
        (rest, rest),
        (rest, rest),
    ]
    u = np.stack([[1 + 0.5 * a, 1 + 0.5 * b] for a, b in pairs])

    def excited(v, own, other):
        return 1.5 * v**2 / (0.6 + v**2 + 1.2 * other**2 + 0.7 * own)

    def rhs(x, v):
        left, right = excited(v[0], x[1], x[2]), excited(v[1], x[3], x[0])
        return np.stack(
            [
                left - x[0],
                0.12 * (3 * x[0] - x[1]),
                right - x[2],
                0.12 * (3 * x[2] - x[3]),
            ]
        )

    x = np.array([[0.5], [1.5], [0.5], [1.5]])
    for _ in range(20000):  # settle at the nominal commands
        x = x + 0.02 * rhs(x, np.ones((2, 1)))
    start = np.repeat(x, 16, axis=1)
    start[0, 14] *= 1.15
    start[2, 15] *= 0.85
    return u, _solve(rhs, start, u)[[0, 2]], ("positive", "positive")


GENERATORS = {
    "duffing": _duffing,
    "store": _store,
    "adapter": _adapter,
    "burst": _burst,
    "twins": _twins,
}


def invented(name: str) -> Events:
    """One invented data set in a fixed random event order."""
    u, y, domains = GENERATORS[name]()
    order = np.random.default_rng(0).permutation(16)
    channels = tuple(f"y{i + 1}" for i in range(len(y)))
    names = tuple(f"event_{i + 1:02d}" for i in range(16))
    return Events(names, TIME, u[order], y.transpose(1, 0, 2)[order], channels, domains)


def _fold(job: tuple[str, int, int, int, bool]) -> tuple:
    """One fit with its held-out errors at the refined step."""
    name, latent, fold, start, linear = job
    events, settings = invented(name), Settings()
    held = [i for i in range(16) if i % settings.folds == fold]
    kept = [i for i in range(16) if i not in held]
    found = fit(events.take(kept), latent, start, settings, linear)
    part, sd = events.take(held), events.outputs.std(axis=(0, 2))
    return job, found.loss, errors(rollout(found, part, 4), part, sd), found.effort


def study(workers: int) -> list[dict]:
    """Held-out errors of both models for every system and latent size."""
    settings, best, effort = Settings(), {}, {}
    jobs = [
        (name, latent, fold, start, linear)
        for linear in (False, True)
        for name in GENERATORS
        for latent in settings.latent
        for fold in range(settings.folds)
        for start in range(settings.starts)
    ]
    with ProcessPoolExecutor(workers) as pool:
        for (name, latent, fold, _, linear), loss, held, used in pool.map(_fold, jobs):
            key = (name, linear, latent)
            effort[key] = effort.get(key, 0.0) + used.cpu_seconds
            if loss < best.get((*key, fold), (np.inf,))[0]:
                best[(*key, fold)] = (loss, held)
    rows = []
    for (name, linear, latent), seconds in effort.items():
        found = [
            best.get((name, linear, latent, k), (np.inf, np.full(4, np.inf)))
            for k in range(settings.folds)
        ]
        held = np.concatenate([f[1] for f in found])
        rows.append(
            {
                "system": name,
                "hidden_states": HIDDEN[name],
                "model": "linear" if linear else "state_space",
                "latent": latent,
                "training_loss": float(np.mean([f[0] for f in found])),
                "held_out_mean": float(held.mean()),
                "held_out_median": float(np.median(held)),
                "held_out_worst": float(held.max()),
                "cpu_seconds_per_fit": seconds / settings.folds / settings.starts,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"use a new file: {args.output}")
    rows = study(args.workers)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows in {args.output}")


if __name__ == "__main__":
    main()
