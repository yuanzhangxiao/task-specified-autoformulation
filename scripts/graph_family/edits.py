"""Explicit sparse corrections on a known bounded feedback graph."""

from __future__ import annotations

import math
from itertools import combinations_with_replacement

import numpy as np

from scripts.orion_cycles import oscillator as base

N = len(base.NAMES)
FACTORS = ("M", "Q", "x", "v")
CHANNELS = ("storage", "speed", "activation", "recovery", "readout")
CAP = 3.0


def _library() -> dict[str, tuple[int, tuple[int, ...]]]:
    """Exclude duplicate transient terms, bypasses and direct linear couplings."""
    menu = {}
    for d in (1, 2, 3):
        for indices in combinations_with_replacement(range(4), d):
            name = "".join(FACTORS[i] for i in indices)
            for j, key in enumerate(CHANNELS):
                if key in ("activation", "recovery") and name in ("x", "v", "Q", "MQ"):
                    continue
                if key == "readout" and (d == 1 or "Q" in name):
                    continue
                menu[f"{key}/{name}"] = (j, indices)
    return menu


MENU = _library()


def validate(terms: tuple[str, ...]) -> None:
    if len(terms) != len(set(terms)) or any(k not in MENU for k in terms):
        raise ValueError("Unknown or duplicate correction")


def bounds(terms: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    validate(terms)
    extra = np.full(len(terms), CAP)
    return np.r_[base.LOW, -extra], np.r_[base.HIGH, extra]


def names(terms: tuple[str, ...]) -> tuple[str, ...]:
    validate(terms)
    return (*base.NAMES, *terms)


def describe(terms: tuple[str, ...]) -> dict[str, str]:
    """Export formulas as inert text for people. Numerical code uses fixed slots."""
    from scripts.orion_cycles.model import equations

    validate(terms)
    result = equations()
    result["M"] = "input_shape*m"
    result["Q"] = "input_shape*q/2"
    for i, key in enumerate(CHANNELS):
        result["E_" + key] = (
            " + ".join(
                f"coefficient[{term}]*" + "*".join(FACTORS[j] for j in MENU[term][1])
                for term in terms
                if MENU[term][0] == i
            )
            or "0"
        )
    result["speed"] = "(" + result["speed"] + ")*exp(log(2)*tanh(E_speed))"
    result["drive"] += " + E_activation"
    result["dm/ds"] = "memory_rate*q*exp(log(2)*tanh(E_storage))"
    result["dv/ds"] += " + E_recovery*(1-v^2)"
    result["dy/ds"] = result["dy/ds"].replace(
        "follower_read*v)", "follower_read*v+E_readout)"
    )
    return result


def field(state, u, p, terms, lib=math, cut=False):
    """Signed state memory, activation, follower, measured output."""
    m, x, v, y = state
    k, decay, a, nu = p[:4]
    f = lib.tanh(p[9] * u) / p[9]
    stored = 0.0 if cut else m
    q = f - stored
    factors = (p[9] * stored, 0.5 * p[9] * q, x, v)
    changes = [0.0] * 5
    for value, key in zip(p[N:], terms, strict=True):
        j, indices = MENU[key]
        changes[j] = changes[j] + value * math.prod(factors[idx] for idx in indices)
    storage, clock, activation, recovery, readout = changes
    beta, w, _, c, speed = base.loop(stored, p, lib)
    speed *= lib.exp(math.log(2) * lib.tanh(clock))
    drive = c + beta * x - w * v + (p[7] + p[19] * stored) * q + activation
    dx = speed * a * (lib.tanh(drive) - x)
    dv = speed * nu * (x - v) + ((p[21] + p[20] * stored) * q + recovery) * (1 - v * v)
    source = p[12] + p[13] * lib.tanh(
        p[14] * x + p[15] + p[16] * stored + p[17] * v + readout
    )
    return (
        k * (f - m) * lib.exp(math.log(2) * lib.tanh(storage)),
        dx,
        dv,
        source - decay * y,
    )
