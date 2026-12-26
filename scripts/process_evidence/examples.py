"""Synthetic controls. Construction receives only roles and training rows."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from scipy.integrate import solve_ivp

from autoformalism.research.formal_task import Task
from scripts.feedback_paths.public import Brief

CASES = ("accumulation", "shared_loss", "adaptation")
TRAIN = (
    (0.8,),
    (0.25,),
    (0.6,),
    (1.2,),
    (2.0,),
    (1.45, 0.4),
    (0.35, 1.85),
    (1.6, 1.05, 0.2),
)
NEW = ((1.7,), (0.5, 1.38), (2.25, 0.18, 1.15))


def contract(kind: str):
    """The same two roles, preparation and budget, with an explicit process type."""
    if kind not in CASES:
        raise ValueError("Unknown synthetic process")
    task = Task.model_validate(
        {
            "interpolation": "piecewise_linear",
            "target_access": "initial_only",
            "supplied_histories": "inputs_and_auxiliaries",
            "parameters": "shared",
            "observation_error": "unspecified",
            "initialization": "common_hidden_preparation",
            "channels": [
                {
                    "name": "signal",
                    "role": "targets",
                    "unit": "",
                    "domain": "unspecified" if kind == "accumulation" else "positive",
                },
                {
                    "name": "forcing",
                    "role": "external_inputs",
                    "unit": "",
                    "use": "required",
                },
            ],
            "mechanisms": [
                {"source": "forcing", "target": "signal", "kind": "delayed_path"}
            ],
        }
    )
    terms = [kind]
    if kind == "accumulation":
        terms.append("opposition")
    claims = [
        {
            "kind": s,
            "source": "u1" if s in ("opposition", "adaptation") else "y1",
            "target": "y1",
            "citation": "typed",
        }
        for s in terms
    ]
    return Brief("", task), {"process": claims, "strict": claims, "triggers": [kind]}


def initial(kind):
    return {"accumulation": 0.30, "shared_loss": 0.55, "adaptation": 0.5}[kind]


def schedule(kind, levels):
    if not 1 <= len(levels) <= 3:
        raise ValueError("Unregistered number of plateaus")
    clock = np.arange(121, dtype=float) / 2
    u = np.full_like(clock, 0.8)
    for i, value in enumerate(levels):
        u[clock >= 6.5 + 18 * i] = value
    return {
        "time": clock.tolist(),
        "inputs": {"forcing": u.tolist()},
        "initial": {"signal": initial(kind)},
        "auxiliaries": {},
        "covariates": {},
    }


def generate(kind, alternative, design):
    """Truth implementation only, using scalar formulas and adaptive integration."""
    u = design["inputs"]["forcing"]
    y0 = initial(kind)
    state = {"accumulation": [y0, 0.07], "shared_loss": [y0, 0.9], "adaptation": [0.0]}[
        kind
    ]
    arc = math.atan if alternative else math.asinh

    def observed(x, v):
        if kind == "adaptation":
            return y0 * math.exp(x[0] + 0.8 * (arc(v / 0.8) - arc(u[0] / 0.8)))
        return x[0]

    def change(x, v):
        y = observed(x, v)
        if kind == "adaptation":
            return [0.17 - 0.34 * y]
        if kind == "accumulation":
            effect = math.atan(x[1]) if alternative else math.tanh(x[1])
            return [0.38 * v - 0.25 * y - 0.5 * effect, 0.45 * y]
        flux = x[1] * (0.32 * math.atan(1.2 * y) if alternative else 0.18 * y)
        return [0.45 * v - 0.16 * y - flux, 0.15 + 0.06 * y - 0.13 * x[1] - flux]

    out = [y0]
    for j, (left, right) in enumerate(pairwise(design["time"])):
        span = right - left

        def rhs(time, x, a=u[j], v=u[j + 1], width=span):
            return change(x, a + (v - a) * time / width)

        s = solve_ivp(
            rhs, (0, span), state, method="DOP853", rtol=2.0e-12, atol=1.0e-13
        )
        if not s.success:
            raise ValueError("Failed control generation")
        state = s.y[:, -1]
        out.append(float(observed(state, u[j + 1])))
    return out


def series(kind, alternative):
    rows = []
    for j, pattern in enumerate(TRAIN):
        q = schedule(kind, pattern)
        y = generate(kind, alternative, q)
        del q["initial"]
        rows.append(q | {"targets": {"signal": y}, "trajectory_id": f"train_{j:03}"})
    return rows
