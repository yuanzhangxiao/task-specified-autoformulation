"""Four explicit signed variables with an excitatory and inhibitory response."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from scripts.orion_cycles import oscillator
from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh

# Keep the scaling and preparation convention of the one-saturation fit.
if (
    oscillator.NAMES[4:6] != ("excess_gain", "restoring")
    or oscillator.NAMES[18] != "speed_gain"
):
    raise RuntimeError("Incompatible predecessor coordinate order")
BOX = {
    **{k: oscillator.BOX[k] for k in oscillator.NAMES[:4]},
    "activation_feedback": (1.01, 10.0),
    "inhibition": (0.05, 10.0),
    **{k: oscillator.BOX[k] for k in oscillator.NAMES[6:19]},
    "excitation": (0.05, 10.0),
    "opponent_bias": (-3.0, 3.0),
    "opponent_memory": (-7.0, 7.0),
    "opponent_innovation": (-7.0, 7.0),
}
BOX.update(activation_scale=(0.25, 8.0), follower_read=(-5.0, 5.0))
NAMES = tuple(BOX)
LOW, HIGH = np.array(list(BOX.values())).T
QUICK = (7, 22)
VERSION = "opposing-saturations-1"


def equations():
    return {
        "convention": (
            "Same scales and orientation as the predecessor. "
            "Shared signed initial states."
        ),
        "input": "f=tanh(s*u)/s, q=f-m, R=1+eta*(s*m)^2",
        "initial": "m=0, x=x0, v=v0, y=observed initial output in signed coordinates",
        "memory": "dm/dt=k*q",
        "activation": "dx/dt=a*R*(tanh(beta*x-w*v+b+g*m+j*q)-x)",
        "opposition": "dv/dt=nu*R*(tanh(alpha*x+h+r*m+l*q)-v)",
        "output": "dy/dt=B+A*tanh(c*x+d+e*m+p*v)-lambda*y",
        "keys": dict(
            zip(
                [
                    "k",
                    "lambda",
                    "a",
                    "nu",
                    "beta",
                    "w",
                    "b",
                    "j",
                    "g",
                    "s",
                    "x0",
                    "v0",
                    "B",
                    "A",
                    "c",
                    "d",
                    "e",
                    "p",
                    "eta",
                    "alpha",
                    "h",
                    "r",
                    "l",
                ],
                NAMES,
                strict=True,
            )
        ),
    }


def field(z, u, p, lib=math, *, cut=""):
    """Positive leak rates. Each feedback state stays inside [-1,1]."""
    m, x, v, y = z
    f = lib.tanh(p[9] * u) / p[9]
    store = 0.0 if cut == "memory" else m
    R = 1 + p[18] * (p[9] * store) ** 2
    q = f - store
    feedback = 0.0 if cut == "inhibition" else v
    activate = p[4] * x - p[5] * feedback + p[6] + p[8] * store + p[7] * q
    oppose = p[19] * x + p[20] + p[21] * store + p[22] * q
    source = p[12] + p[13] * lib.tanh(p[14] * x + p[15] + p[16] * m + p[17] * v)
    return (
        p[0] * (f - m),
        p[2] * R * (lib.tanh(activate) - x),
        p[3] * R * (lib.tanh(oppose) - v),
        source - p[1] * y,
    )


def parameters(model):
    if (
        model.get("protocol") != VERSION
        or model.get("equations") != equations()
        or set(model["parameters"]) != set(NAMES)
    ):
        raise ValueError("Wrong model")
    p = np.array([model["parameters"][k] for k in NAMES])
    if not np.all((p >= LOW) & (p <= HIGH)):
        raise ValueError("Out of bounds")
    return p


@lru_cache(maxsize=48)
def _kernel(length, cut):
    import casadi as ca

    p = ca.SX.sym("p", len(NAMES))
    z = ca.SX.sym("z", 4)
    w = ca.SX.sym("w", 3)
    dt, a, b = ca.vertsplit(w)

    def rhs(q, u):
        return ca.vertcat(*field(ca.vertsplit(q), u, ca.vertsplit(p), ca, cut=cut))

    A = rhs(z, a)
    B = rhs(z + dt * A / 2, (a + b) / 2)
    C = rhs(z + dt * B / 2, (a + b) / 2)
    D = rhs(z + dt * C, b)
    return ca.Function(
        "simulate", [z, w, p], [z + dt * (A + 2 * B + 2 * C + D) / 6]
    ).mapaccum(length)


def replay(e: Event, p, factor, cut=""):
    table, ends = mesh(e, STEP, factor)
    y0 = [0.0, p[10], p[11], e.y[0]]
    values = np.asarray(_kernel(len(table), cut)(y0, table.T, p)).T
    if (
        not np.isfinite(values).all()
        or np.max(abs(values[:, :3] * [p[9], 1.0, 1.0])) > 1.00001
    ):
        raise ValueError("Numerically unresolved state")
    return values[ends]


def checked(e, p, cut=""):
    """Compare every hidden state as well as the emitted observation."""
    before = replay(e, p, 4, cut)
    for factor in (8, 16, 32, 64):
        fine = replay(e, p, factor, cut)
        gap = float(np.max(abs(fine - before)))
        if gap <= 1e-5:
            return fine, gap, factor
        before = fine
    raise ValueError("Unknown integration accuracy")
