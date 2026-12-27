"""Recheck the same model on a full forcing clock with possibly sparse targets."""

from __future__ import annotations

import numpy as np

from scripts.effect_verifier import checks, pipeline
from scripts.feedback_paths import fit, graph, integrate
from scripts.mechanism_effects import (
    directions,
    measure,
    routes,
    stability,
    system,
    variations,
)
from scripts.process_evidence import determine

from .training import Training


def visible(t: Training, x: np.ndarray):
    """Downsample only the behavioral test, and only if the forcing is unchanged.

    If a step corner would disappear, keep the full ODE solution and withhold
    the empirical recovery test. Never pass interpolated observations as data.
    """
    mesh = t.data.mesh
    curves = mesh.outputs(
        x, [integrate.inputs(r) for r in t.rows], t.brief.task.names("targets")
    )
    masks = np.split(t.measured, mesh.batch.sizes.cumsum()[:-1])
    rows, selected = [], []
    for r, c, m in zip(t.rows, curves, masks, strict=True):
        idx = np.r_[True, m]
        clock = np.asarray(r["time"])
        for v in (r["inputs"] | r["auxiliaries"]).values():
            filled = np.interp(clock, clock[idx], np.asarray(v)[idx])
            if not np.allclose(v, filled, atol=0, rtol=8 * np.finfo(float).eps):
                return [], []

        def keep(s, mask=idx):
            return {k: np.asarray(values)[mask].tolist() for k, values in s.items()}

        rows.append(
            r
            | {
                "time": clock[idx].tolist(),
                **{k: keep(r[k]) for k in ("inputs", "auxiliaries", "targets")},
            }
        )
        selected.append(keep(c))
    return rows, selected


def checked(t: Training, s: system.System, loss: float) -> measure.Pair:
    """Replicate the resolution rule using the actual sample mask for the loss."""
    steps = s.fine
    high = variations.integrate(s, steps)
    error = t.loss(high.predictions)["loss"]
    if not np.isclose(error, loss, rtol=1e-8, atol=1e-10):
        raise ValueError("Measured training loss mismatch")
    while True:
        low = high
        steps *= 2
        high = variations.integrate(s, steps)
        delta = max(
            float(measure.changes(getattr(low, n), getattr(high, n)).max())
            for n in ("predictions", *measure.OBSERVED, *measure.RELEASED)
        )
        if delta <= measure.MESH or steps >= measure.MAX_FACTOR * s.fine:
            return measure.Pair(low, high, error, steps, delta)


def sparse(t: Training, record: dict, probes: set):
    """Use the same fitted equation, interventions, evidence and proof thresholds."""
    b, d = t.brief, t.data
    res = record["result"]
    model = graph.restore(b, record["option"]["model"])
    f = integrate.Field.build(b, model)
    theta = np.asarray(res["theta"])
    x, audit = fit.check(f, d.mesh, theta)
    if res["issues"] or audit["issues"]:
        raise ValueError("Ineligible deployment")
    edges = fit.edge_profile(f, d.mesh, x, theta)
    if edges != res["edges"]:
        raise ValueError("Changed active edges")
    flow, profile, cost, safe = determine.common(b, t.rows, record)
    s = system.fitted(b, d.mesh, record)
    region = directions.field_bounds(b, d.mesh, model, theta)
    try:
        pair = checked(t, s, res["loss"])
    except ArithmeticError as exc:
        obs = parts = {"status": "unresolved", "reason": str(exc), "endpoint": "rate"}
    else:
        obs = measure.report(s, pair, region)
        parts = routes.split(s, region, pair.steps)
        if stability.flagged(parts):
            parts = stability.repeat(s, region, pair.steps, False)
    recovery = {}
    if any(p.kind == "adaptation" for p in probes):
        rows, predicted = visible(t, x)
        if rows:
            recovery = pipeline._recovery(b, rows, predicted, profile, probes)
    return checks.Model(profile, flow, theta.tolist(), safe, recovery, obs, parts), cost


def assemble(t: Training, record: dict, probes: set):
    if not t.measured.all():
        return sparse(t, record, probes)
    return pipeline.assemble(t.brief, t.rows, t.data, record, probes)
