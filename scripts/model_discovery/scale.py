"""Exhibit continuous latent-unit ambiguities of the fitted process grammar."""

from __future__ import annotations

import math

import numpy as np

from scripts.feedback_paths import fit, graph, integrate

DIMENSIONLESS = {"sat", "hill", "inhibit", "sin", "tanh", "log"}


def components(
    model: graph.Model, gains: np.ndarray
) -> tuple[list[list[str]], list[str]]:
    """Recipients of a shared nonzero term must share its unit change."""
    groups = [{z} for z in model.z]
    for f, g in zip(model.flows, gains, strict=True):
        if not g or len(f.effects) < 2:
            continue
        linked = {s[1:] for s in f.effects}
        for c in groups.copy():
            if linked & c:
                groups.remove(c)
                linked.update(c)
        groups.append(linked)
    z = set(model.z)
    return sorted(sorted(c) for c in groups if c <= z), sorted(
        a for c in groups if c - z for a in c & z
    )


def exponents(field: integrate.Field, theta: np.ndarray, group: set[str]) -> np.ndarray:
    """For every coefficient specify the power of the common positive scale."""
    if not group or group - set(field.model.z):
        raise ValueError("Only hidden coordinates can be rescaled")
    if theta.shape != (field.count,) or not np.isfinite(theta).all():
        raise ValueError("Invalid fitted parameter vector")
    r = np.zeros(field.count, dtype=int)
    for j, flow in enumerate(field.model.flows):
        powers = {int(v[1:] in group) for v in flow.effects}
        if len(powers) > 1 and theta[j]:
            raise ValueError("A shared gain cannot have different scales")
        factors = flow.factors
        if flow.shape != "level":
            if flow.shape not in DIMENSIONLESS:
                raise ValueError("Unknown scaling law")
            r[field.widths[j]] = int(factors[0] in group)
            factors = factors[1:]
        r[j] = min(powers) - sum(u in group for u in factors)
    for i, j in field.initials.items():
        r[j] = int(field.states[i] in group)
    return r


def log_interval(
    theta: np.ndarray, power: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> dict:
    """One free scale at a time. The fitter box is a separate convention."""
    if np.any(theta < lo) or np.any(theta > hi):
        return {"status": "outside_original_box"}
    left, right = -math.inf, math.inf
    for x, k, a, b in zip(theta, power, lo, hi, strict=True):
        if not k or not x:
            continue
        if x < 0:
            x, a, b = -x, -b, -a
        h = math.log(x)
        v = (math.log(a) - h if a > 0 else -math.inf) / int(k)
        w = (math.log(b) - h) / int(k)
        left = max(left, min(v, w))
        right = min(right, max(v, w))
    return {
        "status": "in_box",
        "log_min": left if math.isfinite(left) else None,
        "log_max": right if math.isfinite(right) else None,
    }


def audit(t, trial: dict) -> dict:
    """Combine an algebraic transport certificate with a direct numerical check."""
    if "model" not in trial["option"]:
        return {"status": "outside_process_grammar"}
    b, d = t.brief, t.data
    model = graph.restore(b, trial["option"]["model"])
    theta = np.asarray(trial["result"]["theta"], dtype=float)
    field = integrate.Field.build(b, model)
    free, anchored = components(model, theta[: len(model.flows)])
    if not free:
        return {"status": "no_free_component", "tied_to_output": anchored, "groups": []}
    _, lo, hi = fit.initialize(field, d, 0)
    solver = integrate.Integrator(field, d.mesh, integrate.FINE)
    original = field.values(solver.run(theta)[0], theta)
    groups = []
    for members in free:
        powers = exponents(field, theta, set(members))
        scaled = np.ldexp(theta, powers)
        transformed = field.values(solver.run(scaled)[0], scaled)
        changed = np.array([name in members for name in field.states])
        expected = original * np.where(changed, 2.0, 1.0)[:, None]
        discrepancy = np.abs(transformed - expected)
        if not np.all(np.isfinite(discrepancy)):
            raise ValueError("Nonfinite change of scale")
        groups.append(
            {
                "members": members,
                "coefficient_powers": powers.tolist(),
                "factor": 2,
                "rescaled": scaled.tolist(),
                "in_box": bool(((scaled >= lo) & (scaled <= hi)).all()),
                "scale_limits": log_interval(theta, powers, lo, hi),
                "max_output_change_sd": float(
                    np.max(discrepancy[: len(b.y)] * d.mesh.weight[:, None])
                ),
                "max_transform_error": float(
                    np.max(discrepancy / (1 + np.abs(expected)))
                ),
                "hidden_change": {
                    n: float(np.max(np.abs(original[field.states.index(n)])))
                    for n in members
                },
            }
        )
    return {
        "status": "positive_scale_family",
        "groups": groups,
        "tied_to_output": anchored,
    }
