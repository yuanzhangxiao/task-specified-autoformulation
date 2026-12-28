"""Exploratory fixed-coefficient perturbations, strictly downstream of selection."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from scripts.feedback_paths import fit, graph, integrate
from scripts.graph_release import locks


def standardized(t, before: np.ndarray, after: np.ndarray) -> dict:
    """Compare trajectories at fixed starts with training event weights."""
    if before.shape != after.shape or before.shape != t.data.reference.shape:
        raise ValueError("Unmatched responses")
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("Nonfinite response")
    shifts = (before - after) * t.data.mesh.weight[:, None]
    groups = np.split(shifts, t.data.mesh.batch.sizes.cumsum()[:-1], axis=1)
    squares = np.stack([np.mean(part**2, axis=1) for part in groups])
    return {
        "rms_change": float(np.sqrt(squares.mean())),
        "max_change": float(np.abs(shifts).max()),
        "rms_by_target": np.sqrt(squares.mean(axis=0)).tolist(),
        "rms_by_event": np.sqrt(squares.mean(axis=1)).tolist(),
    }


def probe(t, record: dict) -> list[dict]:
    """A zero gain silences both ends of a shared rate. Never refit or reselect."""
    if not t.measured.all() or t.noisy:
        raise ValueError("Use the complete clean training panel")
    opt = record["option"]
    if "readout" in opt:
        return []  # use the separate clamped-intermediate test for integral outputs
    model = graph.restore(t.brief, opt["model"])
    field = integrate.Field.build(t.brief, model)
    theta = np.array(record["result"]["theta"], dtype=float)
    mesh = t.data.mesh
    n = len(t.brief.y)
    before, status = fit.check(field, mesh, theta)
    if status["issues"] or before is None:
        raise ValueError("Could not reproduce accepted training fit")
    original = t.loss(before[:n])["loss"]
    if not np.isclose(original, record["result"]["loss"], rtol=1e-8, atol=1e-11):
        raise ValueError("Unexpected fitted trajectory")
    checks = []
    for i, f in enumerate(model.flows):
        x = theta.copy()
        x[i] = 0.0
        alternative, audit = fit.check(field, mesh, x)
        row = {
            "index": i,
            "term": asdict(f),
            "gain": float(theta[i]),
            "loss_before": original,
            "issues": audit["issues"],
        }
        if not audit["issues"] and alternative is not None:
            other = t.loss(alternative[:n])["loss"]
            row.update(
                loss_after=other,
                delta_loss=other - original,
                **standardized(t, before[:n], alternative[:n]),
            )
        checks.append(row)
    return locks.plain(checks)
