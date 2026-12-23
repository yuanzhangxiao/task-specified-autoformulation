"""Private continuous-time systems. Each update is exact for held inputs.

All hidden coordinates start at zero. The rival substrate obeys w'=a(v+0.45b-w),
with b the optional third driver. The shared readout also contains a nuisance
balance. The queried contribution is algebraic (C), dynamic (H), or zero (N).
In C/H paired controls, both labels have the same direct component. The H
member additionally responds to a gated history which remains exactly zero
on that pair's schedules. Scientific labels are witnessed off design.
"""

from __future__ import annotations

import numpy as np

from scripts.orion_assessment.records import CLASSES


def _gate(kind: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    if kind == "alphabet":
        return u * (1 - u * u)
    if kind == "gated":
        return u * np.maximum(v, 0)
    if kind == "tied":
        return u - v
    return u


def _drive(family: str, u: np.ndarray, v: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Held equilibrium or instantaneous response."""
    match family:
        case "linear":
            return u
        case "binding":
            return u * (1 + 0.35 * np.tanh(v)) / (1 + 0.8 * u * u + 0.22 * np.tanh(b))
        case "resonance":
            return u * (1 + 0.38 * v)
        case "transport":
            return np.arctan(u * (1 + 0.32 * np.tanh(v - b)))
        case "opponent":
            return u * u / (0.32 + u * u) * (1 + 0.35 * np.tanh(v + b))
        case _:
            raise ValueError("Unknown law")


def _flow(d: dict, state: tuple, p, u, v, b, dt: float) -> tuple:
    """Return the exact pair of hidden coordinates after a constant-input step."""
    z, s = state
    h = d["rate"] * dt
    match d["family"]:
        case "linear":
            return z + (p - z) * -np.expm1(-h), s
        case "binding":
            # z' = r (1 + k u^2 + .22 tanh(b)) (p-z).
            rate = h * (1 + d["saturation"] * u * u + 0.22 * np.tanh(b))
            return z + (p - z) * -np.expm1(-rate), s
        case "resonance":
            # z'' + 2a z' + (a^2+omega^2)(z-p) = 0, s=z'.
            a, w = d["decay"], d["omega"]
            c = np.cos(w * dt)
            sinc = np.sin(w * dt) / w
            e = np.exp(-a * dt)
            return (
                p + e * ((c + a * sinc) * (z - p) + sinc * s),
                e * ((c - a * sinc) * s - (a * a + w * w) * sinc * (z - p)),
            )
        case "transport":
            # z' = r sinh(p-z). The half-angle tanh decays exponentially.
            return p + 2 * np.arctanh(np.tanh((z - p) / 2) * np.exp(-h)), s
        case "opponent":
            # z'=r(v)(p-z), s'=r(v)(z-s). Read out z-1.15s.
            k = h * (1 + 0.5 * np.tanh(v))
            return p + (z - p) * np.exp(-k), p + np.exp(-k) * (s - p + k * (z - p))
        case _:
            raise ValueError("Unknown law")


def clean(d: dict, label: str, x: np.ndarray) -> np.ndarray:
    """Read the state at the knot before stepping with the current command."""
    if label not in CLASSES:
        raise ValueError("Unknown scientific class")
    q, r, *extra = d["roles"]
    family = d["family"]
    u, v = x[:, q], x[:, r]
    b = x[:, extra[0]] if extra else np.zeros_like(v)
    gated = _gate(d["stratum"], u, v)
    drive = _drive(family, gated, v, b)
    paired_direct = {m["label"] for m in d["members"]} == {"C", "H"}
    direct = _drive(family, u, v, b) if paired_direct else np.zeros_like(v)
    clock = d["time"]
    z, s, w = np.zeros((3, len(x)))
    y = np.empty_like(v, dtype=float)
    for j, t in enumerate(clock):
        nuisance = 0.48 * w
        if family != "linear":
            nuisance = (
                nuisance
                + 0.31 * np.sin(1.6 * v[:, j])
                - 0.24 * b[:, j]
                + 0.13 * v[:, j] * b[:, j]
            )
        effect = direct[:, j]
        if label == "C" and not paired_direct:
            effect = drive[:, j]
        if label == "H":
            history = z - 1.15 * s if family == "opponent" else z
            if family == "transport":
                history = history * (1 + 0.35 * np.tanh(w))
            effect = effect + history
        y[:, j] = d["start"] + nuisance + d["gain"] * effect
        if j + 1 < len(clock):
            dt = clock[j + 1] - t
            w = w + (v[:, j] + 0.45 * b[:, j] - w) * -np.expm1(-d["rival"] * dt)
            if label == "H":
                z, s = _flow(d, (z, s), drive[:, j], gated[:, j], v[:, j], b[:, j], dt)
    return y


def certify(d: dict, label: str) -> None:
    """Validate every positive dependence on an independent admissible pulse."""
    n = len(d["time"])
    x = np.zeros((2, len(d["roles"]), n))
    q, r, *_ = d["roles"]
    x[:, r, 1:] = 0.28
    a, b = n // 4, n // 2
    x[1, q, a:b] = 0.64
    y = clean(d, label, x)
    delta = np.abs(y[1] - y[0])
    if not np.isfinite(delta).all() or np.any(delta[:a]):
        raise ValueError("Noncausal response")
    valid = {
        "N": not np.any(delta),
        "C": np.max(delta[a:b]) > 1e-6 and not np.any(delta[b:]),
        "H": np.max(delta[b:]) > 1e-6,
    }
    if not valid[label]:
        raise ValueError("False class certificate")
