"""Replay fitting events only for statements about compensation after a step."""

from __future__ import annotations

import math

import numpy as np

from scripts.feedback_paths import behavior, fit, graph, integrate
from scripts.feedback_paths.public import Brief


def summarize(row: dict, pred: dict) -> dict:
    """Require a real excursion and a smaller final distance from the start."""
    ref = row["observed"]
    obs, sim = ref["height"], pred["height"]
    tol = math.sqrt(math.ulp(1.0)) * abs(obs)
    informative = abs(obs) - abs(ref["tail"]) > tol
    matches = (
        abs(sim) > tol and (sim > 0) == (obs > 0) and abs(sim) - abs(pred["tail"]) > tol
    )
    return row | {"predicted": pred, "informative": informative, "returns": matches}


def inspect(brief: Brief, rows: list[dict], curves: list[dict]) -> list[dict]:
    """Apply the same held-level detection as the earlier descriptive analysis."""
    if len(rows) != len(curves):
        raise ValueError("Expected a curve per fitting schedule")
    # Reuse the previous event detector. One fitted candidate occupies every
    # comparison position and produces just one record per informative change.
    panel = [{"arms": {k: {"predicted": y} for k in behavior.METHODS}} for y in curves]
    reverse = {v: k for k, v in brief.keys.items()}
    out = []
    for row in behavior.sustained(rows, panel):
        measured = {k: v for k, v in row.items() if k not in behavior.METHODS}
        if row["source"] not in reverse:
            continue
        measured.update(source=reverse[row["source"]], target=reverse[row["target"]])
        out.append(summarize(measured, row[behavior.METHODS[0]]))
    return out


def replay(
    brief: Brief,
    data: integrate.Data,
    rows: list[dict],
    model: graph.Model,
    trial: dict,
) -> list[dict]:
    """Use the retained mesh and optimizer point. A replay cannot improve a fit."""
    field = integrate.Field.build(brief, model)
    states, status = fit.check(field, data.mesh, np.array(trial["theta"]))
    if status["issues"]:
        raise ValueError("Eligible training fit changed")
    errors = (states[: len(brief.y)] - data.reference) * data.mesh.weight[:, None]
    parts = np.split(errors, np.cumsum(data.mesh.batch.sizes)[:-1], axis=1)
    score = float(np.mean([np.mean(p**2, axis=1) for p in parts]))
    if not math.isclose(score, trial["loss"], rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("Wrong coefficients or training events")
    curves = data.mesh.outputs(
        states, [integrate.inputs(row) for row in rows], brief.task.names("targets")
    )
    return inspect(brief, rows, curves)
