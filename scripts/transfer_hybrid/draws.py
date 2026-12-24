"""Independent evaluation-only ODE generators. Search must not import this file."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.linalg import expm
from scipy.special import erf

from scripts.orion_constructed import design, mechanism

from .devices import Case
from .records import Request, Sample, Training

BRIEF = (
    "Predict a single real sensor output from the supplied command histories. "
    "The internal states and which commands matter are unknown."
)
# The source label is never part of a task.
CONTROL = ("linear", "square", "cube", "linear")
EXTENDED = ("atan", "asinh", "rectify", "abs", "erf", "softplus", "exp_abs", "peak")


def _stimuli(r: np.random.Generator) -> np.ndarray:
    """Twelve train histories, then six matched contrasts including excursions."""
    commands = np.zeros((24, 65, 3))
    for signal in commands[:12]:
        for col in signal.T:
            knots = [
                int(r.integers(1, 5)),
                *sorted(r.choice(np.arange(8, 62), 5, replace=False)),
                65,
            ]
            for i, j in pairwise(knots):
                col[i:j] = r.uniform(-1.55, 1.55)
    for i, pair in enumerate(commands[12:].reshape(6, 2, 65, 3)):
        a = int(r.integers(3, 14))
        b = a + int(r.integers(6, 29))
        for j in range(3):
            pair[:, 4:19, j] = r.normal() * 0.35
            pair[:, 31:48, j] = r.uniform(-0.7, 0.7)
        pair[1, a:b, i % 3] += 1.15 if i < 3 else -2.25
    return commands


def _nonlinear(x: np.ndarray, name: str) -> np.ndarray:
    return {
        "linear": lambda t: t,
        "square": np.square,
        "cube": lambda t: t**3,
        "atan": np.arctan,
        "asinh": np.arcsinh,
        "rectify": lambda t: np.maximum(0, t),
        "abs": np.abs,
        "erf": erf,
        "softplus": lambda t: np.logaddexp(0, t) - np.log(2),
        "exp_abs": lambda t: 1 - np.exp(-np.abs(t)),
        "peak": lambda t: t / (1 + t * t),
    }[name](x)


def _flow(x: np.ndarray, k: float, mode: int) -> np.ndarray:
    """Zero-order hold matrix exponential, not the numerical constructor."""
    if mode == 3:
        m = np.array([[0.0, 1.0, 0.0], [-1.0, -0.4, 1.0], [0.0, 0.0, 0.0]])
    else:
        m = np.array([[-1.0, 0.0, 1.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    step = expm(m * k)
    z = np.zeros((2, len(x)))
    result = np.empty_like(x)
    for i, u in enumerate(x.T):
        result[:, i] = (z[0], z[1], z[0] - z[1], z[0])[mode]
        z = step[:2, :2] @ z + step[:2, 2:3] * u
    return result


def _case(x, y, z, w, dt, details):
    specs = Training(Sample(x, y), np.zeros(len(x), dtype=int), BRIEF, float(dt))
    return Case(specs, Request(z, 0), w, details | {"output": 0})


def controlled(i: int, seed: np.random.SeedSequence) -> Case:
    """Balance placement, time profile, polarity and nuisance driver."""
    parms, histories, noise = map(np.random.default_rng, seed.spawn(3))
    x = _stimuli(histories)
    a, b, _ = parms.permutation(3).tolist()
    rate = float(parms.uniform(0.105, 0.46))
    nuisance = float(parms.uniform(0.055, 0.32))
    gain = float(parms.choice([-1, 1]) * parms.uniform(0.6, 1.4))
    bias = float(parms.uniform(-0.35, 0.35))
    if i < 16:
        op = CONTROL[i // 4]
        order = (i // 2 + i // 4) % 2
        group = "included"
    else:
        op = EXTENDED[i % 8]
        order = (i // 8) % 2
        group = "outside"
    # For the extra family shift profile on the second exposure to each law.
    mode = (i % 4 + (1 if i >= 24 else 0)) % 4
    q = x[:, :, a]
    y = (
        _flow(_nonlinear(q, op), rate, mode)
        if not order
        else _nonlinear(_flow(q, rate, mode), op)
    )
    y = bias + gain * y + 0.29 * _flow(x[:, :, b], nuisance, 0)
    y[:, 1:] += noise.normal(0, 0.012, y[:, 1:].shape)
    audit = {
        "group": group,
        "system": f"Draw {i + 1:02d}",
        "driver": a,
        "other": b,
        "law": op,
        "mode": mode,
        "post": bool(order),
        "rate": rate,
        "auxiliary_rate": nuisance,
        "coefficient": gain,
        "bias": bias,
        "noise": 0.012,
    }
    return _case(x[:12], y[:12], x[12:], y[12:], 1.0, audit)


def unfamiliar(i: int, seed: np.random.SeedSequence) -> Case:
    """Use independent nonlinear generators with fresh parameters and histories."""
    params, disturbance, a, b = map(np.random.default_rng, seed.spawn(4))
    roles = params.permutation(3).tolist()
    d = {
        "roles": roles,
        "query": roles[0],
        "pairs_a": 6,
        "time": np.linspace(0, 1, 33).tolist(),
        "signals": {
            "a": int.from_bytes(a.bytes(16), "little"),
            "b": int.from_bytes(b.bytes(16), "little"),
        },
        "members": [{"label": "H"}],
        "stratum": "mixed",
        "family": design.FAMILIES[1 + i % 4],
        "rate": float(params.uniform(4, 13)),
        "decay": float(params.uniform(1.4, 4.2)),
        "omega": float(params.uniform(6, 16)),
        "rival": float(params.uniform(2.8, 10)),
        "start": float(params.uniform(-1, 1)),
        "saturation": float(params.uniform(0.6, 1.9)),
        "gain": float(params.choice([-1, 1]) * params.uniform(0.45, 1.15)),
    }
    mechanism.certify(d, "H")

    def panel(code):
        s = design.commands(d, code)
        design.verify(d, s)
        y = mechanism.clean(d, "H", s)
        y[:, 1:] += disturbance.normal(0, 0.012, y[:, 1:].shape)
        return s.transpose(0, 2, 1), y

    audit = {
        "group": "transfer",
        "system": f"Draw {33 + i:02d}",
        "driver": roles[0],
        "law": d["family"],
        "generator": d,
        "noise": 0.012,
    }
    return _case(*panel("a"), *panel("b"), 1 / 32, audit)


def synthetic(entropy: int):
    """Use one prespecified panel without probing and redrawing difficult cases."""
    for i, seed in enumerate(np.random.SeedSequence(entropy).spawn(48)):
        yield controlled(i, seed) if i < 32 else unfamiliar(i - 32, seed)
