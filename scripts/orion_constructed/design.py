"""Custodian only. Fresh draws, blind IDs, schedules and hidden equivalence blocks."""

from __future__ import annotations

from itertools import combinations, pairwise, product

import numpy as np

from scripts.orion_assessment.records import CLASSES

SEED = 8745496385265584691171700930201
FAMILIES = ("linear", "binding", "resonance", "transport", "opponent")
STRENGTH = {
    "return": (6.0, 11.0),
    "weak": (0.12, 0.46),
    "mixed": (0.6, 1.8),
    "persistent": (2.0, 5.0),
}


def _blocks():
    """Each class has 80 independent designs plus 16 members of paired controls."""
    for f, s, c in product(FAMILIES, STRENGTH, CLASSES):
        for _ in range(4):
            yield f, s, (c,)
    for labels in combinations(CLASSES, 2):
        for i, s in enumerate(("alphabet",) * 3 + ("gated",) * 3 + ("tied",) * 2):
            yield FAMILIES[i % len(FAMILIES)], s, labels


def designs() -> list[dict]:
    ids, params, settings, errors = [
        np.random.default_rng(child) for child in np.random.SeedSequence(SEED).spawn(4)
    ]
    blocks = []
    for family, stratum, labels in _blocks():
        size = int(params.choice([2, 3]))
        order = params.permutation(size).tolist()
        intervals = int(params.choice([16, 20, 24, 28, 32]))
        sd = float(params.uniform(0.035, 0.125))
        gain = sd * float(
            params.choice([-1, 1]) * params.uniform(*STRENGTH.get(stratum, (3.0, 7.0)))
        )
        blocks.append(
            {
                "block": ids.bytes(12).hex(),
                "family": family,
                "stratum": stratum,
                "query": order[0],
                "roles": order,
                "time": np.linspace(0, 1, intervals + 1).tolist(),
                "sd": sd,
                "start": float(params.uniform(-1.0, 1.0)),
                "gain": gain,
                "rate": float(params.uniform(4.0, 13.0)),
                "decay": float(params.uniform(1.4, 4.2)),
                "omega": float(params.uniform(6.0, 16.0)),
                "rival": float(params.uniform(2.8, 10.0)),
                "saturation": float(params.uniform(0.6, 1.9)),
                "pairs_a": int(params.integers(4, 9)),
                "signals": {
                    k: int.from_bytes(settings.bytes(16), "little") for k in ("a", "b")
                },
                "members": [
                    {
                        "name": ids.bytes(12).hex(),
                        "label": label,
                        "noise": {
                            k: int.from_bytes(errors.bytes(16), "little")
                            for k in ("a", "b")
                        },
                    }
                    for label in labels
                ],
            }
        )
    return blocks


def _pulse(d: dict, panel: str, i: int, rng: np.random.Generator) -> np.ndarray:
    n = len(d["time"]) - 1
    p = np.zeros(n + 1)
    onset = int(rng.integers(2, n // 2))
    stop = int(rng.integers(onset + max(2, n // 8), n - n // 5))
    persistent = (
        i % 3 == 0
        if panel == "a"
        else d["stratum"] == "persistent" or (d["stratum"] == "mixed" and i >= 6)
    )
    sign = rng.choice([-1, 1])
    level = sign * (1.0 if d["stratum"] == "alphabet" else rng.uniform(0.56, 1.28))
    if persistent:
        p[onset:] = level
    else:
        p[onset:stop] = level
        if d["stratum"] == "mixed" and i % 2 == 0:
            p[stop + 1 : n - 1] = -0.55 * level
    return p


def commands(d: dict, panel: str) -> np.ndarray:
    """Distinct companion histories, each duplicated once. Randomize event order."""
    if panel not in ("a", "b"):
        raise ValueError("Unknown panel")
    rng = np.random.default_rng(d["signals"][panel])
    n = len(d["time"]) - 1
    count = d["pairs_a"] if panel == "a" else 8
    q, v, *rest = d["roles"]
    x = np.zeros((2 * count, len(d["roles"]), n + 1))
    for i in range(count):
        pair = x[2 * i : 2 * i + 2]
        for channel in [v, *rest]:
            knots = [
                1,
                *sorted(rng.choice(np.arange(2, n), size=3, replace=False)),
                n + 1,
            ]
            for a, b in pairwise(knots):
                level = rng.uniform(-1.22, 1.22)
                if d["stratum"] == "gated" and channel == v:
                    level = -abs(level)
                pair[:, channel, a:b] = level
        pulse = _pulse(d, panel, i, rng)
        if d["stratum"] == "tied":
            pair[:, q] = pair[:, v] = pulse
        else:
            pair[1, q] = pulse
    return x[rng.permutation(len(x))]


def verify(d: dict, x: np.ndarray) -> None:
    """Check event support without assuming row order or learning from outputs."""
    if not np.isfinite(x).all() or np.max(abs(x)) > 1.5 or np.any(x[:, :, 0]):
        raise ValueError("Invalid command or starts")
    q = d["query"]
    rest = np.delete(x, q, axis=1)
    _, inv, counts = np.unique(rest, axis=0, return_inverse=True, return_counts=True)
    if not np.all(counts == 2):
        raise ValueError("Expected disjoint matching pairs")
    for i in range(len(counts)):
        a, b = x[inv.reshape(-1) == i, q]
        if np.array_equal(a, b) != (d["stratum"] == "tied"):
            raise ValueError("Unexpected intervention support")
