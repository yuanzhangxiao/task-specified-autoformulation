"""A nonlinear state-space model that starts exactly at the observed outputs.

    x = (s, z)      dx/dt = A x + B f(u) + c + W tanh(V [x, f(u)] + b)
    o = s + r(z, u)      r(z, u) = D z + E f(u) + G tanh(H [z, f(u)] + g)

``o`` has one scaled coordinate per output and ``z`` is the latent state. All events
share every parameter, also the latent start ``z0``. The first states start at
``s(0) = o(0) - r(z0, u(0))``, so a forecast begins exactly at the observed output for
any parameters. The readout ``r`` lets an output respond to an input at once, as an
algebraic output does. Without the two tanh layers the model is linear and
time-invariant.

The input is the piecewise-linear interpolant of its knots. Every Runge-Kutta step lies
inside one knot interval, so no step crosses a corner. Derivatives with respect to all
parameters are integrated together with the states and are exact for the discrete steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

LIMIT = 1e6  # a scaled state beyond this has diverged


@dataclass(frozen=True)
class Layout:
    """Sizes of a model and the place of every block in its parameter vector."""

    outputs: int
    latent: int
    features: int  # input features f(u)
    hidden: int  # units of the tanh layer in the rates; 0 for a linear model
    readout: int  # units of the tanh layer in the readout

    @property
    def states(self) -> int:
        return self.outputs + self.latent

    @cached_property
    def blocks(self) -> dict[str, tuple[slice, tuple[int, ...]]]:
        n, y, z, f = self.states, self.outputs, self.latent, self.features
        h, q = self.hidden, self.readout
        shapes = {
            "A": (n, n),
            "B": (n, f),
            "c": (n,),
            "W": (n, h),
            "V": (h, n + f),
            "b": (h,),
            "z0": (z,),
            "D": (y, z),
            "E": (y, f),
            "G": (y, q),
            "H": (q, z + f),
            "g": (q,),
        }
        out, at = {}, 0
        for name, shape in shapes.items():
            size = int(np.prod(shape))
            out[name] = (slice(at, at + size), shape)
            at += size
        return out

    @cached_property
    def size(self) -> int:
        return self.blocks["g"][0].stop

    def get(self, p: np.ndarray, name: str) -> np.ndarray:
        place, shape = self.blocks[name]
        return p[place].reshape(shape)


def _rows(values: np.ndarray, count: int) -> np.ndarray:
    """Derivative of ``M v`` with respect to a matrix M with ``count`` rows."""
    events, size = values.shape
    out = np.zeros((events, count, count, size))
    diagonal = np.arange(count)
    out[:, diagonal, diagonal, :] = values[:, None, :]
    return out.reshape(events, count, count * size)


def _rates(m: Layout, p: np.ndarray, x: np.ndarray, f: np.ndarray, sensitive: bool):
    """Rates of all events, with their derivatives by state and by parameter."""
    a, b, c, w, v, offset = (m.get(p, k) for k in ("A", "B", "c", "W", "V", "b"))
    xf = np.concatenate([x, f], axis=1)
    t = np.tanh(xf @ v.T + offset)
    dx = x @ a.T + f @ b.T + c + t @ w.T
    if not sensitive:
        return dx
    n, d = m.states, 1.0 - t * t
    gain = w[None] * d[:, None, :]  # events, states, units
    by_state = a[None] + gain @ v[:, :n]
    by_parameter = np.zeros((len(x), n, m.size))
    for name, block in (("A", x), ("B", f), ("W", t)):
        by_parameter[:, :, m.blocks[name][0]] = _rows(block, n)
    by_parameter[:, :, m.blocks["c"][0]] = np.eye(n)
    by_parameter[:, :, m.blocks["V"][0]] = (
        gain[:, :, :, None] * xf[:, None, None, :]
    ).reshape(len(x), n, -1)
    by_parameter[:, :, m.blocks["b"][0]] = gain
    return dx, by_state, by_parameter


def _readout(m: Layout, p: np.ndarray, z: np.ndarray, f: np.ndarray, sensitive: bool):
    """Immediate part of the outputs, with derivatives by latent state and parameter."""
    d, e, g, h, offset = (m.get(p, k) for k in ("D", "E", "G", "H", "g"))
    zf = np.concatenate([z, f], axis=1)
    t = np.tanh(zf @ h.T + offset)
    r = z @ d.T + f @ e.T + t @ g.T
    if not sensitive:
        return r
    y = m.outputs
    gain = g[None] * (1.0 - t * t)[:, None, :]
    by_latent = d[None] + gain @ h[:, : m.latent]
    by_parameter = np.zeros((len(z), y, m.size))
    for name, block in (("D", z), ("E", f), ("G", t)):
        by_parameter[:, :, m.blocks[name][0]] = _rows(block, y)
    by_parameter[:, :, m.blocks["H"][0]] = (
        gain[:, :, :, None] * zf[:, None, None, :]
    ).reshape(len(z), y, -1)
    by_parameter[:, :, m.blocks["g"][0]] = gain
    return r, by_latent, by_parameter


def simulate(
    m: Layout,
    p: np.ndarray,
    start: np.ndarray,
    inputs: np.ndarray,
    steps: np.ndarray,
    features,
    refine: int = 1,
    sensitive: bool = False,
):
    """Integrate all events; None if any of them diverges.

    ``start`` holds the scaled outputs at time zero, (events, outputs). ``inputs`` holds
    raw knot values, (events, inputs, knots), and ``steps`` the knot distances. Each
    interval is split into ``refine`` equal steps of the classical Runge-Kutta method.
    Returns outputs (events, outputs, knots) and, if asked, their derivatives.
    """
    events, y, z, knots = len(start), m.outputs, m.latent, inputs.shape[2]
    latent = np.broadcast_to(m.get(p, "z0"), (events, z))
    out = np.empty((events, y, knots))
    out[:, :, 0] = start
    first = features(inputs[:, :, 0])
    if sensitive:
        r, by_latent, by_parameter = _readout(m, p, latent, first, True)
        dz = np.zeros((events, z, m.size))
        dz[:, :, m.blocks["z0"][0]] = np.eye(z)
        dx = np.concatenate([-(by_parameter + by_latent @ dz), dz], axis=1)
        slopes = np.zeros((events, y, knots, m.size))
    else:
        r = _readout(m, p, latent, first, False)
    x = np.concatenate([start - r, latent], axis=1)
    for i in range(knots - 1):
        h = steps[i] / refine
        left, change = inputs[:, :, i], (inputs[:, :, i + 1] - inputs[:, :, i]) / refine
        for j in range(refine):
            f1, f2, f3 = (features(left + (j + a) * change) for a in (0.0, 0.5, 1.0))
            if sensitive:
                k1, j1, q1 = _rates(m, p, x, f1, True)
                d1 = j1 @ dx + q1
                k2, j2, q2 = _rates(m, p, x + h / 2 * k1, f2, True)
                d2 = j2 @ (dx + h / 2 * d1) + q2
                k3, j3, q3 = _rates(m, p, x + h / 2 * k2, f2, True)
                d3 = j3 @ (dx + h / 2 * d2) + q3
                k4, j4, q4 = _rates(m, p, x + h * k3, f3, True)
                d4 = j4 @ (dx + h * d3) + q4
                dx = dx + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
            else:
                k1 = _rates(m, p, x, f1, False)
                k2 = _rates(m, p, x + h / 2 * k1, f2, False)
                k3 = _rates(m, p, x + h / 2 * k2, f2, False)
                k4 = _rates(m, p, x + h * k3, f3, False)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.abs(x) < LIMIT):
            return None
        f = features(inputs[:, :, i + 1])
        if sensitive:
            r, by_latent, by_parameter = _readout(m, p, x[:, y:], f, True)
            slopes[:, :, i + 1] = dx[:, :y] + by_parameter + by_latent @ dx[:, y:]
        else:
            r = _readout(m, p, x[:, y:], f, False)
        out[:, :, i + 1] = x[:, :y] + r
    return (out, slopes) if sensitive else out
