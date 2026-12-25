"""Independent nonlinear systems used only by the prospective evaluator.

All reported current laws act on the present input. History rivals evolve by
exact held-input flows. The shared nuisance dynamics never use the query.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from . import systems as s

FAMILIES = ("transient", "storage", "threshold", "adaptation")
REGIMES = (*s.REGIMES, "weak_training")
REPEATS = 12
SEED = 1648266444327


def laws(family: str, u: np.ndarray, v: np.ndarray, dt: float) -> tuple:
    """A current-only law and an alternative retaining the past of u."""
    relax = s._lowpass
    if family == "transient":
        f = np.cbrt(u) * (1 + 0.35 * np.sin(v))
        return f, f - relax(f, dt * (0.8 + 0.2 * np.abs(v)))
    if family == "storage":
        f = u / (1 + np.abs(u))
        # z' = f(1-z²), z(0) = 0.
        return f, np.column_stack(
            [np.zeros(len(u)), np.tanh(dt * np.cumsum(f[:, :-1], axis=1))]
        )
    if family == "threshold":
        f = np.sign(u) * np.maximum(np.abs(u) - 0.52, 0.0) * 2
        z = relax(f, dt * (1 + 2 * np.abs(f)))
        return f, z / (1 + z**2)
    if family == "adaptation":
        # A step elicits a response that decays as two pools equilibrate.
        f = np.expm1(0.8 * u)
        return f, (relax(f, dt * 2.6) - relax(f, dt * 0.32)) * (1 + 0.3 * relax(v, dt))
    raise ValueError("Unknown law")


def draws(seed: int = SEED, reps: int = REPEATS):
    """Three classes share nuisance and schedules but have independent errors."""
    gen = np.random.default_rng(seed)
    for f, regime, _ in product(FAMILIES, REGIMES, range(reps)):
        rng, names, sa, sb, *errors = [
            np.random.default_rng(k)
            for k in np.random.SeedSequence(
                int.from_bytes(gen.bytes(16), "little")
            ).spawn(10)
        ]
        block = names.bytes(12).hex()
        roles = rng.permutation(int(rng.integers(2, 5))).tolist()
        u, v, *others = roles
        n = int(rng.choice([18, 22, 26, 32]))
        dt = float(rng.uniform(3.0, 10.0) / n)
        sd = float(rng.uniform(0.045, 0.145))
        gain = float(
            rng.choice([-1, 1]) * rng.uniform(*s.GAINS.get(regime, (0.35, 0.62)))
        )
        a = s.schedules(sa, regime, True, n, int(rng.integers(5, 10)), roles)
        b = s.schedules(sb, regime, False, n, 8, roles)
        if regime == "weak_training":
            a[:, u] *= 0.055
        merged = np.concatenate([a, b])
        drive, w = merged[:, u], merged[:, v]
        if regime == "unexcited":
            drive = drive * np.maximum(w, 0)
        nuisance = w + 0.4 * merged[:, others].sum(axis=1)
        base = (
            float(rng.uniform(-2, 2))
            + 0.09 * nuisance
            + 0.17 * s._lowpass(np.arctan(nuisance), 0.65 * dt)
        )
        c, h = laws(f, drive, w, dt)
        ia, ib = sa.permutation(len(a)), sb.permutation(len(b))
        for j, signal in enumerate((np.zeros_like(c), c, h)):
            y = base + gain * signal
            if not np.isfinite(y).all() or np.any(y[:, 0] != base[0, 0]):
                raise ValueError("Nonfinite response or differing start")
            y_a, y_b = y[: len(a)], y[len(a) :]
            x, z = s.known_sizes(b, y_b, u)
            if (j == 0 and x[1]) or (j < 2 and z[1]):
                raise ValueError("Definition of the null was violated")
            yield s.Draw(
                names.bytes(12).hex(),
                {
                    "time": (dt * np.arange(n + 1)).tolist(),
                    "query": u,
                    "sd": sd,
                    "a": {
                        "x": a[ia].tolist(),
                        "y": s._measure(y_a, errors[j * 2], sd)[ia].tolist(),
                    },
                    "b": {"x": b[ib].tolist()},
                },
                {"y": s._measure(y_b, errors[j * 2 + 1], sd)[ib].tolist()},
                {
                    "class": s.CLASSES[j],
                    "block": block,
                    "family": f,
                    "regime": regime,
                    "x": x,
                    "z": z,
                    "sd": sd,
                },
            )
