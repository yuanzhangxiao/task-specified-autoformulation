"""Reusable integration of the two signed feedback families at finer resolution."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from scripts.bounded_readout import refit
from scripts.orion_cycles import oscillator as cycle
from scripts.orion_feedback.data import Event
from scripts.orion_feedback.dynamics import STEP, mesh
from scripts.orion_stability import oscillator as cubic

FAMILIES = {"cycle": cycle, "cubic": cubic}


@lru_cache(maxsize=48)
def _kernel(key, cut, length):
    import casadi as ca

    field = FAMILIES[key].field
    p = ca.SX.sym("p", len(FAMILIES[key].NAMES))
    z = ca.SX.sym("z", 4)
    w = ca.SX.sym("w", 3)
    dt, a, b = ca.vertsplit(w)
    x = ca.vertsplit(p)

    def rhs(q, u):
        return ca.vertcat(*field(ca.vertsplit(q), u, x, ca, cut=cut))

    A = rhs(z, a)
    B = rhs(z + dt * A / 2, (a + b) / 2)
    C = rhs(z + dt * B / 2, (a + b) / 2)
    D = rhs(z + dt * C, b)
    nxt = z + dt * (A + 2 * B + 2 * C + D) / 6
    return ca.Function("integrate", [z, w, p], [nxt]).mapaccum(length)


def replay(key, e, p, factor, cut=False):
    """RK4 with input knots respected and all intermediate grids retained."""
    table, ends = mesh(e, STEP, factor)
    start = np.array([0.0, p[10], p[11], e.y[0]])
    values = np.asarray(_kernel(key, cut, len(table))(start, table.T, p)).T
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite replay")
    if key == "cycle" and np.max(abs(values[:, :3] * [p[9], 1.0, 1.0])) > 1.00001:
        raise ValueError("Invariant set exceeded")
    return values[ends]


def verify(key, e, p):
    """Resolve *all* four coordinates on successive dyadic refinements."""
    previous = replay(key, e, p, 2)
    distances = []
    for k in (4, 8, 16, 32, 64):
        fine = replay(key, e, p, k)
        difference = float(np.max(abs(fine - previous)))
        distances.append(difference)
        # Retain both independent resolution requirements.
        if k >= 8 and difference <= 1.0e-5:
            return fine[:, -1], {"factor": k, "successive_maxima": distances}
        previous = fine
    raise ValueError("Unresolved mesh after final refinement")


def assess(key, data, p):
    """Repeat training, input perturbation and activity probes at verified grids."""
    effects = {
        "cycle": {"excess_gain": 4, "restoring": 5},
        "cubic": {"self_feedback": 2, "opposing_coupling": 3},
    }
    model = FAMILIES[key]
    curves = [verify(key, e, p) for e in data]
    resolution = [s for _, s in curves]
    y = np.concatenate([z for z, _ in curves])
    labels = np.concatenate([e.y[1:] for e in data])
    w = np.concatenate(
        [np.full(len(e.t) - 1, 1.0 / (len(e.t) - 1) / len(data)) for e in data]
    )

    def effect(response):
        return float(np.sqrt(np.sum(w * (np.concatenate(response) - y) ** 2)))

    def deletion(q, *, cut=False, silence=False):
        return effect(
            [
                replay(
                    key,
                    Event(e.t, e.u * 0.0 if silence else e.u, e.y),
                    q,
                    s["factor"],
                    cut,
                )[:, -1]
                for e, s in zip(data, resolution, strict=True)
            ]
        )

    probes = {}
    probes["memory_to_loop"] = deletion(p, cut=True)
    probes["command"] = deletion(p, silence=True)
    for label, index in (effects[key] | {"memory": 0, "generation": 13}).items():
        z = p.copy()
        z[index] *= 0.0 if not index else 0.95
        probes[label] = deletion(z)
    if min(probes.values()) <= 1.0e-5:
        raise ValueError("Unresolved training pathway effect")
    sizes = []

    def check(e):
        vals, r = verify(key, e, p)
        sizes.append(r["factor"])
        return vals

    revised = [
        effect([check(Event(e.t, e.u * r, e.y)) for e in data]) ** 2
        for r in (0.975, 1.025)
    ]
    t = np.linspace(
        0.0,
        float(np.median([e.t[-1] for e in data])),
        int(np.median([len(e.t) for e in data])),
    )
    y0 = float(np.median([e.y[0] for e in data]))
    sweep = np.concatenate(
        [
            check(Event(t, np.full_like(t, sgn), np.full_like(t, y0)))
            for sgn in (-1.0, 1.0)
        ]
    )
    low = min(e.y.min() for e in data) - 0.5
    high = max(e.y.max() for e in data) + 0.5
    extra = float(np.mean((sweep - np.clip(sweep, low, high)) ** 2))
    loss = float(np.sum(w * (y - labels) ** 2))
    change = sum(revised) * 0.5
    return {
        "mesh": resolution,
        "largest_probe_factor": max(sizes),
        "probe_rms_output_sd": probes,
        "training_nmse": loss,
        "equilibria": [
            {"input": v, **model.equilibrium(p, v)} for v in (-1.0, 0.0, 1.0)
        ],
        "selection": {
            "risk": loss + extra + change,
            "nmse": loss,
            "plateau_penalty": extra,
            "command_change": change,
            "plateau_range": [float(sweep.min()), float(sweep.max())],
        },
    }


def predict(key, model, request):
    family = refit.FAMILIES[key]
    p = refit.point(family, model)
    src, tg = model["input"], model["target"]
    scale = model["scales"]
    raw = family.event(request, src, tg, training=False)
    e = family.normalize(scale, raw)
    a, b = model["orientation"]
    y, grid = verify(key, Event(e.t, e.u * a, e.y * b), p)
    curve = scale["output_origin"] + b * scale["output"] * y
    return {"values": [float(raw.y[0]), *curve.tolist()], "grid": grid}
