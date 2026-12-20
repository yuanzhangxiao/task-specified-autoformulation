"""A separate model class with bounded phase speed and a saturating readout."""

from __future__ import annotations

import math
from functools import lru_cache, partial
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_feedback import model
from scripts.orion_feedback.data import Event, event, normalize, prepare, start_evidence
from scripts.orion_feedback.dynamics import STEP, mesh
from scripts.orion_feedback.optimize import _derivatives, _filter

VERSION = "bounded-phase-1"
NAMES = (
    "memory_rate",
    "output_rate",
    "frequency",
    "phase0",
    "bias",
    "amplitude",
    "sharpness",
    "read_memory",
    "cosine",
    "sine",
    "stored",
    "curvature",
    "stored_cos",
    "stored_sin",
    "innovation_cos",
    "innovation_sin",
)
LOW = np.array(
    [
        0.02,
        0.01,
        0.05,
        -4 * math.pi,
        -4.0,
        0.02,
        0.25,
        -4.0,
        -2.0,
        -2.0,
        -4.0,
        -4.0,
        -4.0,
        -4.0,
        -4.0,
        -4.0,
    ]
)
HIGH = np.array(
    [
        16.0,
        5.0,
        4.0,
        4 * math.pi,
        4.0,
        6.0,
        4.0,
        4.0,
        2.0,
        2.0,
        4.0,
        4.0,
        4.0,
        4.0,
        4.0,
        4.0,
    ]
)
STARTS = ((0.5, 1.0), (3.0, 1.0), (0.5, 1.25), (3.0, 1.25))
CAP = 75
FINAL = 160


def _field(state, u, p, lib=math):
    m, theta, y = state
    k, d, w, _, b, amp, h, j, c, s, f, g, v, z, a, r = p
    x = lib.cos(theta)
    q = lib.sin(theta)
    feedback = (
        c * x + s * q + m * (f + g * m + v * x + z * q) + (u - m) * (a * x + r * q)
    )
    omega = w * lib.exp(lib.tanh(feedback))
    return k * (u - m), omega, b + amp * lib.tanh(h * x + j * m) - d * y


def _oriented(data: list[Event]) -> tuple[list[Event], list[int]]:
    """Use an odd empirical moment to fix each signed coordinate when possible."""

    def direction(z):
        for power in (3, 1, 5):
            moment = float(np.mean(z**power))
            if abs(moment) > 1e-10:
                return 1 if moment > 0 else -1
        return 1

    a = direction(np.concatenate([e.u for e in data]))
    b = direction(np.concatenate([e.y for e in data]))
    values = [Event(e.t, e.u * a, e.y * b) for e in data]
    values.sort(key=lambda e: (tuple(e.t), tuple(e.u), tuple(e.y)))
    return values, [a, b]


def _turns(y):
    hits = sorted(
        (int(i), sign)
        for sign in (-1, 1)
        for i in find_peaks(sign * y, prominence=0.25)[0]
    )
    return int(bool(hits)) + sum(i[1] != j[1] for i, j in pairwise(hits))


def _spectral(data: list[Event], decay: float) -> tuple:
    """Initialization by pooled weighted harmonic regression on inferred drives."""
    t = np.concatenate([e.t for e in data])
    driver = np.concatenate([_derivatives(e)[0] + decay * e.y for e in data])
    weights = np.concatenate(
        [
            np.full(len(e.y), 1 / np.sqrt(len(e.y) * (0.05 + np.mean(e.u**2))))
            for e in data
        ]
    )
    # The oscillator must fit at least a cycle into a typical observation window.
    slow = 2 * np.pi / np.median([e.t[-1] for e in data])
    if slow >= HIGH[2]:
        raise ValueError("Insufficient horizon for the permitted frequency range")
    wc = weights * driver

    def energy(freq):
        a = weights[:, None] * np.column_stack(
            [np.ones_like(t), np.cos(freq * t), np.sin(freq * t)]
        )
        coeff = np.linalg.lstsq(a, wc, rcond=1e-10)[0]
        return float(np.sum(np.square(a @ coeff - wc)))

    w = min(np.geomspace(max(slow, LOW[2]), HIGH[2], 81), key=energy)
    return t, driver, weights, float(w)


def _seed(data, decay, summary, k, shift):
    t, driver, weights, freq = summary
    w = min(freq * shift, HIGH[2])
    memory = np.concatenate([_filter(e.t, e.u, k) for e in data])
    design = np.column_stack([np.ones_like(t), np.cos(w * t), np.sin(w * t), memory])
    b, c, s, mem = np.linalg.lstsq(
        design * weights[:, None], driver * weights, rcond=1e-10
    )[0]
    amp = max(1.1 * np.hypot(c, s), 0.25)
    phase = math.atan2(-s, c)
    return np.clip(
        [k, decay, w, phase, b, amp, 1.25, mem / amp, *([0.0] * 8)], LOW, HIGH
    )


@lru_cache(maxsize=3)
def _kernel(length: int):
    import casadi as ca

    n = len(NAMES)
    p = ca.SX.sym("p", n)
    x = ca.SX.sym("x", 3)
    mat = ca.SX.sym("mat", 3, n)
    knot = ca.SX.sym("knot", 5)
    dt, start, end, first, y0 = ca.vertsplit(knot)
    z = ca.if_else(first, ca.vertcat(0.0, p[3], y0), x)

    def field(state, u):
        return ca.vertcat(*_field(ca.vertsplit(state), u, ca.vertsplit(p), ca))

    a = field(z, start)
    b = field(z + 0.5 * dt * a, 0.5 * (start + end))
    c = field(z + 0.5 * dt * b, 0.5 * (start + end))
    d = field(z + dt * c, end)
    nxt = z + (dt / 6) * (a + 2 * (b + c) + d)
    derivatives = ca.jacobian(nxt, p) + ca.jacobian(nxt, x) @ ca.if_else(
        first, 0.0, mat
    )
    step = ca.Function(
        "rotor",
        [ca.vertcat(x, ca.vec(mat)), p, knot],
        [ca.vertcat(nxt, ca.vec(derivatives)), ca.horzcat(nxt[2], derivatives[2, :]).T],
    )
    params = ca.MX.sym("params", n)
    signal = ca.MX.sym("signal", 5, length)
    _, values = step.mapaccum(length)(ca.DM.zeros(3 * (n + 1)), params, signal)
    return ca.Function("simulate", [params, signal], [ca.densify(values)])


class Simulation:
    """Reuse a fixed transcription for all starts, resetting once per trajectory."""

    def __init__(self, data: list[Event], factor: int):
        blocks = []
        y = []
        ends = []
        weights = []
        counts = 0
        for e in data:
            grid, last = mesh(e, STEP, factor)
            block = np.zeros((len(grid), 5))
            block[:, :3] = grid
            block[0, 3:] = [1, e.y[0]]
            blocks.append(block)
            ends.append(counts + last)
            counts += len(grid)
            y.append(e.y[1:])
            weights.append(np.full(len(last), 1 / np.sqrt(len(last) * len(data))))
        self.y = np.concatenate(y)
        self.w = np.concatenate(weights)
        self.ends = np.concatenate(ends)
        self.param = np.empty(len(NAMES))
        self.blocks = np.vstack(blocks)
        self.buffer = np.empty((counts, 1 + len(NAMES)))
        self.kernel = _kernel(counts)
        self.handle, self.run = self.kernel.buffer()
        self.handle.set_arg(0, memoryview(self.param))
        self.handle.set_arg(1, memoryview(self.blocks.ravel()))
        self.handle.set_res(0, memoryview(self.buffer.ravel()))

    def eval_point(self, p):
        self.param[:] = p
        self.run()
        if self.handle.ret():
            raise ValueError("Failed phase simulation")
        z = self.buffer[self.ends]
        if not np.isfinite(z).all():
            raise ValueError("Invalid phase simulation")
        return z[:, 0], z[:, 1:]


def _refine(sim: Simulation, p: np.ndarray, locked: bool, cap: int) -> dict:
    free = [i for i in range(len(p)) if i != 1 or not locked]
    cache = {}

    def residual(x):
        trial = p.copy()
        trial[free] = x
        curve, jac = sim.eval_point(trial)
        cache["jac"] = sim.w[:, None] * jac[:, free]
        return sim.w * (curve - sim.y)

    fit = least_squares(
        residual,
        p[free],
        lambda _: cache["jac"],
        bounds=(LOW[free], HIGH[free]),
        max_nfev=cap,
        x_scale="jac",
        ftol=1e-7,
    )
    point = p.copy()
    point[free] = fit.x
    return {
        "point": point.tolist(),
        "evaluations": int(fit.nfev),
        "converged": bool(fit.success),
        "termination": str(fit.message),
        "loss": float(2 * fit.cost),
        "active_bounds": [
            NAMES[i] for i, a in zip(free, fit.active_mask, strict=True) if a
        ],
    }


def _curve(e, params, factor):
    grid, ends = mesh(e, STEP, factor)
    result = [float(e.y[0])]
    x = (0.0, params[3], result[0])

    def inc(rate, h):
        return tuple(v + h * q for v, q in zip(x, rate, strict=True))

    for i, (h, u, w) in enumerate(grid.tolist()):
        a = _field(x, u, params)
        b = _field(inc(a, h / 2), (u + w) / 2, params)
        c = _field(inc(b, h / 2), (u + w) / 2, params)
        d = _field(inc(c, h), w, params)
        x = inc(
            tuple(v + 2 * m + 2 * n + r for v, m, n, r in zip(a, b, c, d, strict=True)),
            h / 6,
        )
        if not all(math.isfinite(z) for z in x):
            raise ValueError("Unresolved phase trajectory")
        if i == ends[len(result) - 1]:
            result.append(x[2])
    return np.array(result)


def _replay(e, params):
    y = _curve(e, params, 8)
    for factor in (4, 16):
        gap = float(np.max(abs(y - _curve(e, params, factor))))
        if gap <= 1e-5:
            return y, gap
    raise ValueError("Phase trajectory fails mesh agreement")


def _check(data, sim, p):
    y, _ = sim.eval_point(p)

    def trial(indices):
        q = p.copy()
        q[indices] = 0.0
        return sim.eval_point(q)[0]

    no_memory = trial([0])
    no_feedback = trial([8, 9, 12, 13, 14, 15])
    # Cancel m contributions within angular velocity, preserving direct drive
    # and the readout's original memory gain.
    cut = p.copy()
    cut[10:12] = 0.0
    cut[12:14] = cut[14:16]
    no_path = sim.eval_point(cut)[0]
    flat = trial([7, 10, 11, 12, 13, 14, 15])
    probes = {
        key: float(np.linalg.norm(sim.w * (y - alt)))
        for key, alt in [
            ("memory", no_memory),
            ("angular_feedback", no_feedback),
            ("memory_to_phase", no_path),
            ("no_command", flat),
        ]
    }
    if min(probes.values()) <= 1e-5:
        raise ValueError("Inactive memory, feedback or command effect")
    checked = [_replay(e, p.tolist()) for e in data]
    forecast = np.concatenate([a[1:] for a, _ in checked])
    error = float(np.max(abs(y - forecast)))
    if error > 1e-3:
        raise ValueError("Fitting and finer grids disagree")
    return {
        "training_nmse": float(np.sum(np.square(sim.w * (forecast - sim.y)))),
        "training_grid_max_gap": error,
        "fine_grid_max_gap": max(z[1] for z in checked),
        "probe_rms_output_sd": probes,
    }


def _fit(rows, root, pin):
    source, target, s, events = prepare(rows)
    data, signs = _oriented(events)
    evidence = start_evidence(data)
    turns = max(_turns(e.y) for e in data)
    if turns < 3:
        return {"failure": "No training series with three alternating extrema"}
    decay = evidence["decay"] or 0.5
    try:
        init = _spectral(data, decay)
    except ValueError as exc:
        return {"failure": str(exc)}
    coarse = Simulation(data, 1)
    records = []

    def slot(sim, p, cap):
        stage = partial(_refine, sim, p, evidence["decay"] is not None, cap)
        records.append(locks.stage(root, f"start-{len(records)}", pin, stage))

    for k, shift in STARTS:
        slot(coarse, _seed(data, decay, init, k, shift), CAP)
    fine = Simulation(data, 2)
    slot(fine, np.array(min(records, key=lambda r: r["loss"])["point"]), FINAL)

    def fine_loss(r):
        output, _ = fine.eval_point(r["point"])
        return float(np.sum(((output - fine.y) * fine.w) ** 2))

    rejected = []
    for result in sorted(records, key=fine_loss):
        try:
            audit = _check(data, fine, np.array(result["point"]))
        except ValueError as exc:
            rejected.append(str(exc))
            continue
        return model._seal(
            {
                "protocol": VERSION,
                "family": "phase",
                "input": source,
                "target": target,
                "training_nmse": audit["training_nmse"],
                "audit": audit,
                "scales": s,
                "orientation": signs,
                "parameters": dict(zip(NAMES, result["point"], strict=True)),
                "structure": {
                    "m": "Leaky memory of signed command",
                    "phase": "Shared phase on circle, coupled cosine and sine",
                    "feedback": "Phase and memory modulate rotation speed",
                    "y": "Dynamic signed output initialized from its first reading",
                    "contrast": evidence,
                    "maximum_turns": turns,
                    "spectral_start": init[3],
                },
                "equations": {
                    "s": "(time-start_time)/scales.time",
                    "u": "orientation[0]*(input-scales.input_origin)/scales.input",
                    "dm/ds": "memory_rate*(u-m)",
                    "x": "cos(phase)",
                    "q": "sin(phase)",
                    "feedback": "cosine*x+sine*q+m*(stored+curvature*m+stored_cos*x+"
                    "stored_sin*q)+(u-m)*(innovation_cos*x+innovation_sin*q)",
                    "dphase/ds": "frequency*exp(tanh(feedback))",
                    "dy/ds": "bias+amplitude*tanh(sharpness*x+read_memory*m)"
                    "-output_rate*y",
                    "initial": "m=0, phase=phase0, y=orientation[1]*"
                    "(observed_start-scales.output_origin)/scales.output",
                    "observation": "scales.output_origin+"
                    "orientation[1]*scales.output*y",
                },
                "constraints": {
                    "bounds": {
                        n: [float(a), float(b)]
                        for n, a, b in zip(NAMES, LOW, HIGH, strict=True)
                    },
                    "phase": "Modulo 2*pi. Speed between frequency/e and frequency*e",
                    "states": "Signed memory and output. Bounded for bounded drive.",
                },
                "complexity": {
                    "states": 3,
                    "latent": 2,
                    "estimated": len(NAMES),
                    "joint_fit": len(NAMES) - int(evidence["decay"] is not None),
                },
                "converged": result["converged"],
                "optimizer": result,
                "work": {
                    "evaluations": sum(r["evaluations"] for r in records),
                    "rejected": rejected,
                    "attempts": len(records),
                },
            }
        )
    return {
        "failure": "No active and qualified phase trajectory",
        "rejections": rejected,
        "work": {"evaluations": sum(r["evaluations"] for r in records)},
    }


def identity():
    return model.implementation() | {"phase": content_hash(Path(__file__).read_text())}


def fit(rows: list[dict], root: Path) -> dict:
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"training": content_hash(rows)}, code)
        result = locks.stage(root, "fit", pin, partial(_fit, rows, root, pin))
        if identity() != code:
            raise ValueError("Phase code changed during fit")
        return result


def predict(item: dict, request: dict) -> dict:
    if item.get("protocol") != VERSION or item.get("artifact_sha256") != content_hash(
        {k: v for k, v in item.items() if k != "artifact_sha256"}
    ):
        raise ValueError("Invalid phase model")
    s = item["scales"]
    target = item["target"]
    raw = event(request, item["input"], target, training=False)
    e = normalize(s, raw)
    a, b = item["orientation"]
    p = [item["parameters"][k] for k in NAMES]
    if a not in (-1, 1) or b not in (-1, 1) or not np.all((p >= LOW) & (p <= HIGH)):
        raise ValueError("Invalid phase parameters")
    curve, _ = _replay(Event(e.t, a * e.u, b * e.y), p)
    y = s["output_origin"] + b * s["output"] * curve
    if not np.isfinite(y).all():
        raise ValueError("Unresolved response")
    return {target: [float(raw.y[0]), *y[1:].tolist()]}
