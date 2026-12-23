"""Private, fresh design. No access to prior datasets, estimators or metrics.

Use one independent standard normal innovation per event and post-start
time. All conditions share this array for common-random-number comparisons.
The stationary autoregression has lag correlation 0.95. The nonstationary
one uses a correlation increasing linearly from 0.05 to 0.98. Both start
with a standard normal and preserve unit variance at each step. Multiplying
a stationary path by 1/sqrt(chi-square(3)), once per event, gives scaled
Student t(3) marginals with unit variance and infinite fourth moment.

The violation uses a sign-dependent persistent sensor offset, only from the
first nonzero queried sample onward. If B is Bernoulli(0.10) per event,
Z=(0.10-B)/0.30 has mean zero, variance one and nonzero third moment.
On an exposed path, add 0.95*sign(pulse)*Z to a standard Gaussian white
path scaled by sqrt(1-0.95^2). Unexposed readings retain white noise.
The exposed error has different skewness and cross-time covariance even
after return. The conditional output means and pointwise error variance
stay unchanged. The paired difference has nonzero third moment.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from scripts.orion_assessment import systems
from scripts.orion_assessment.generate import validate
from scripts.orion_assessment.records import CLASSES

SEED = 238717080280737685727933
LAWS = ("iid", "ar", "heavy", "nonstationary", "violation")
REPEATS = 8


def designs() -> list[dict]:
    """Draw all independent design blocks without consulting observed outcomes."""
    ids, setup, inputs, errors = [
        np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(4)
    ]
    result = []
    for family, strength, label, rep in product(
        systems.FAMILIES, ("return", "weak"), CLASSES, range(REPEATS)
    ):
        n = int(setup.choice(systems.GRIDS))
        result.append(
            {
                "block": ids.bytes(12).hex(),
                "ids": {law: ids.bytes(12).hex() for law in LAWS},
                "family": family,
                "stratum": strength,
                "repeat": rep,
                "label": label,
                "time": np.linspace(0, 1, n + 1).tolist(),
                "sd": float(setup.uniform(0.027, 0.089)),
                "start": float(setup.uniform(-1.3, 1.3)),
                "query": int(setup.integers(2)),
                "rival_rate": float(setup.uniform(3.0, 9.0)),
                "rate": float(setup.uniform(5.0, 13.0)),
                "gain": float(setup.choice([-1, 1]) * setup.uniform(0.55, 1.30)),
                "step": float(setup.choice([-1, 1]) * setup.uniform(0.65, 1.25)),
                "signal_seed": int.from_bytes(inputs.bytes(16), "little"),
                "noise_seed": int.from_bytes(errors.bytes(16), "little"),
            }
        )
    return result


def autoregress(white: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Innovations scaled to keep each marginal variance equal to one."""
    z = white.copy()
    for j, r in enumerate(rho, start=1):
        z[:, j] = r * z[:, j - 1] + np.sqrt(1 - r * r) * white[:, j]
    return z


def noise_paths(query: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Post-start, unit-scale measurement errors. No future input dependence."""
    count, samples = query.shape
    white = rng.standard_normal((count, samples - 1))
    ar = autoregress(white, np.full(samples - 2, 0.95))
    scales = np.sqrt(rng.chisquare(3, size=(count, 1)))
    offset = (0.1 - (rng.random((count, 1)) < 0.1)) / 0.3
    # Under the registered single-pulse design, this is the sign of the
    # first nonzero command, or zero when no exposure has occurred yet.
    history = np.sign(np.cumsum(query[:, 1:], axis=1))
    skewed = np.sqrt(1 - 0.95**2) * white + 0.95 * history * offset
    return {
        "iid": white,
        "ar": ar,
        "heavy": ar / scales,
        "nonstationary": autoregress(white, np.linspace(0.05, 0.98, samples - 2)),
        "violation": np.where(history == 0, white, skewed),
    }


def check_pairs(d: dict, x: np.ndarray, y: np.ndarray) -> None:
    """Verify disjoint pairs and their class-specific clean response identities."""
    q, rival = x[:, d["query"]], x[:, 1 - d["query"]]
    active = np.any(q != 0, axis=1)
    paired = set()
    for j in np.flatnonzero(active):
        matches = np.flatnonzero((rival == rival[j]).all(axis=1))
        if len(matches) != 2 or active[matches].sum() != 1:
            raise ValueError("Unmatched nuisance history")
        k = next(i for i in matches if i != j)
        paired.update([j, k])
        src = q[j]
        on = np.flatnonzero(src)
        end = on[-1] + 1
        if on[0] == 0 or end >= len(src) or not np.all(src[on[0] : end] == src[on[0]]):
            raise ValueError("Expected one complete pulse")
        contrast = y[j] - y[k]
        if np.any(contrast[: on[0]]):
            raise ValueError("Anticipatory effect")
        label = "H" if np.any(contrast[end:]) else "C" if np.any(contrast) else "N"
        if label != d["label"]:
            raise ValueError("Incorrect clean class or time support")
    if paired != set(range(len(x))):
        raise ValueError("Incomplete pairing")


def generate(d: dict) -> dict:
    """Make all five measurements of the same fresh system together."""
    systems.witness(d, d["label"])
    signals = np.random.default_rng(d["signal_seed"])
    errors = np.random.default_rng(d["noise_seed"])
    packets = {
        name: {k: d[k] for k in ("time", "query", "sd")} for name in d["ids"].values()
    }
    for split in ("a", "b"):
        x = systems.commands(d, signals)
        y = systems.response(d, d["label"], x)
        check_pairs(d, x, y)
        paths = noise_paths(x[:, d["query"]], errors)
        for law, name in d["ids"].items():
            readings = y.copy()
            readings[:, 1:] += d["sd"] * paths[law]
            packets[name][split] = {"x": x.tolist(), "y": readings.tolist()}
    for packet in packets.values():
        validate(packet)
    return packets
