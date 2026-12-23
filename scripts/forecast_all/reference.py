"""An independently fitted prediction reference, with no mechanistic claims.

Each output begins at its measured value. Each basis coordinate obeys
    tau dz/dt = x - z,   z(0) = 0,
for a constant, scaled supplied signal, fixed value, or permitted measured
start. Filter time is in the same units as the event. Fit the linear readout
on all times after zero with an equal weight per fitting event.
"""

from __future__ import annotations

import re

import numpy as np
from scipy.signal import lfilter

from autoformalism.research import (
    formal_task,
    integrated_forecast,
    integrated_specification,
)
from scripts.graph_release import language
from scripts.orion_signed import joint

TIMES = (1 / 4, 1 / 16, 1, 1 / 64)
SIZES = (1, 2, 4)
RIDGE = (1e-8, 1e-5, 1e-2, 1.0)


def explicit_signs(prompt: str, targets: list[str]) -> dict[str, str]:
    """Keep an isolated domain statement even if another clause is unsupported."""
    claims = {y: set() for y in targets}
    for sentence in re.split(r"\.\s+|\n+", prompt.strip()):
        match = re.fullmatch(
            rf"({language.ID}) (?i:must (?:remain|stay|be)) "
            r"(?i:(nonnegative|positive|unrestricted))",
            sentence.strip().removesuffix("."),
        )
        if match and match[1] in claims:
            claims[match[1]].add(match[2].lower())
    return {k: next(iter(v)) for k, v in claims.items() if len(v) == 1}


def roles(prompt: str, rows: list[dict]) -> dict:
    """Respect known exclusions. An unparsed prompt has no scientific clearance."""
    first = integrated_forecast.inputs(rows[0])
    targets = sorted(first["initial"])
    permitted = {
        y: set().union(*(first[k] for k in first if k != "time")) for y in targets
    }
    domains = {}
    if language.portable(prompt):
        try:
            parsed = language.interpret(prompt, rows)
        except language.Unsupported:
            # Incomplete controlled-language parsing can hide a prohibition.
            return {
                "basis": "starts_only",
                "domains": explicit_signs(prompt, targets),
                "permitted": {y: [y] for y in targets},
            }
        for fact in parsed["excluded"]:
            permitted[fact.target].discard(fact.source)
        domains = parsed["domains"]
        basis = "explicit"
    else:
        reading = joint.prose_reader.incumbent(prompt, rows)
        basis = "channel_roles_only"
        if formal_task.marked(prompt):
            domains = formal_task.decode(prompt, rows).domains
            basis = "formal"
        else:
            domains = explicit_signs(prompt, targets)
        if reading:
            _, c = reading
            domains = c["target_domains"]
            basis = "parsed"
            _, bans = integrated_specification._obligations(
                c, joint.solver._rows(rows, "train")[0]
            )
            for y in targets:
                permitted[y].difference_update(bans)
                if c.get("mode") == "isolated":
                    permitted[y].intersection_update(c["isolated_store"].values())
            for u, y in integrated_specification.forbidden_paths(c):
                permitted[y].discard(u)
    return {
        "basis": basis,
        "domains": domains,
        "permitted": {y: sorted(s) for y, s in permitted.items()},
    }


def _filters(time: np.ndarray, x: np.ndarray, tau: float) -> np.ndarray:
    """Closed-form integration of a first-order response to linear interpolation."""
    h = np.diff(time) / tau
    b = -np.expm1(-h)
    weight = np.where(h < 1e-5, h * (0.5 - h / 6 + h * h / 24), 1 - b / h)
    inc = b[:, None] * x[:-1] + weight[:, None] * np.diff(x, axis=0)
    if np.all(h == h[0]):
        return lfilter([1.0], [1.0, -np.exp(-h[0])], inc, axis=0)
    z = np.zeros(x.shape[1])
    for k, a in enumerate(np.exp(-h)):
        z = inc[k] + a * z
        inc[k] = z
    return inc


def _design(events: list[dict]) -> dict:
    """Determine time scale and channel scaling on this fitting subset alone."""
    duration = float(np.median([e["time"][-1] - e["time"][0] for e in events]))
    roles = []
    constant = []
    for role in ("inputs", "auxiliaries", "covariates", "initial"):
        for k in sorted(events[0][role]):
            lo = float(min(np.min(e[role][k]) for e in events))
            hi = float(max(np.max(e[role][k]) for e in events))
            if hi == lo:
                constant.append(k)
                continue
            roles.append([role, k, lo, hi - lo])
    return {
        "tau": [duration * f for f in TIMES],
        "roles": roles,
        "constant": sorted(constant),
    }


def _matrix(d: dict, event: dict) -> np.ndarray:
    t = np.asarray(event["time"], dtype=float)
    parts = [np.ones(len(t))]
    for role, k, lo, width in d["roles"]:
        v = (np.asarray(event[role][k], dtype=float) - lo) / width
        parts.append(np.broadcast_to(v, t.shape))
    block = np.column_stack(parts)
    return np.column_stack([_filters(t, block, tau) for tau in d["tau"]])


def _columns(design: dict, allowed: list[str], size: int) -> list[int]:
    width = 1 + len(design["roles"])
    base = [0] + [
        i + 1 for i, (_, k, _, _) in enumerate(design["roles"]) if k in allowed
    ]
    return [offset * width + j for offset in range(size) for j in base]


def _sample(events: list[dict], rows: list[dict], targets: list[str]) -> tuple:
    d = _design(events)
    xs = []
    ys = []
    for e, r in zip(events, rows, strict=True):
        w = 1 / np.sqrt(len(events) * (len(e["time"]) - 1))
        xs.append(w * _matrix(d, e))
        ys.append(
            w
            * np.column_stack(
                [
                    np.asarray(r["targets"][k][1:], dtype=float)
                    - float(e["initial"][k])
                    for k in targets
                ]
            )
        )
    a = np.vstack(xs)
    return d, a.T @ a, a.T @ np.vstack(ys)


def _coeff(sample: tuple, cols: list[int], j: int, ridge: float) -> np.ndarray:
    _, gram, cross = sample
    return np.linalg.solve(
        gram[np.ix_(cols, cols)] + ridge * np.eye(len(cols)), cross[cols, j]
    )


def fit(scope: dict, rows: list[dict]) -> dict:
    """Choose per-output complexity and regularization by nested event omission."""
    events = [integrated_forecast.inputs(r) for r in rows]
    if len(events) < 2:
        raise ValueError("Need at least two fitting events")
    permitted = scope["permitted"]
    names = sorted(permitted)
    errors = np.zeros((len(names), len(SIZES), len(RIDGE)))
    for i, e in enumerate(events):
        part = _sample(events[:i] + events[i + 1 :], rows[:i] + rows[i + 1 :], names)
        a = _matrix(part[0], e)
        for j, n in enumerate(names):
            actual = np.asarray(rows[i]["targets"][n][1:], dtype=float) - float(
                e["initial"][n]
            )
            for q, size in enumerate(SIZES):
                cols = _columns(part[0], permitted[n], size)
                coeff = np.column_stack(
                    [_coeff(part, cols, j, ridge) for ridge in RIDGE]
                )
                delta = a[:, cols] @ coeff - actual[:, None]
                errors[j, q, :] += np.mean(delta * delta, axis=0) / len(events)
    sample = _sample(events, rows, names)
    chosen = {}
    for j, n in enumerate(names):
        _, q, k = min(
            (errors[j, q, k], q, k)
            for q in range(len(SIZES))
            for k in range(len(RIDGE))
        )
        cols = _columns(sample[0], permitted[n], SIZES[q])
        chosen[n] = {
            "size": SIZES[q],
            "ridge": RIDGE[k],
            "cv_mse": float(errors[j, q, k]),
            "columns": cols,
            "coefficients": _coeff(sample, cols, j, RIDGE[k]).tolist(),
        }
    return {"design": sample[0], "outputs": chosen}


def predict(model: dict, event: dict) -> dict:
    """Use the same readout at every time. Never feed an observed target back."""
    a = _matrix(model["design"], event)
    out = {}
    for target, q in model["outputs"].items():
        start = event["initial"][target]
        y = start + a[:, q["columns"]] @ np.asarray(q["coefficients"])
        out[target] = [start, *y.tolist()]
    return out
