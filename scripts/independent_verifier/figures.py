"""Archive all plot samples at display precision only after scoring the raw curves."""

from __future__ import annotations

import base64
import gzip
import json

import numpy as np

from scripts.feedback_paths import fit, graph, integrate

from . import sources, training


def packed(matrix: np.ndarray) -> dict:
    """Use each trace's own range. Every knot remains, including the two endpoints."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 3 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("Invalid event by target by knot array")
    low = values.min(axis=-1, keepdims=True)
    width = values.max(axis=-1, keepdims=True) - low
    ticks = np.rint((values - low) / np.where(width == 0, 1.0, width) * 65535.0).astype(
        "<u2"
    )
    delta = np.diff(ticks, axis=-1, prepend=np.zeros_like(ticks[..., :1]))
    return {
        "shape": list(values.shape),
        "base": low.ravel().tolist(),
        "scale": (width / 65535.0).ravel().tolist(),
        "values": base64.b64encode(delta.astype("<u2").tobytes()).decode("ascii"),
    }


def schedules(data: training.Training) -> dict:
    """Use only recorded targets, preserving all time points of the forcing."""
    targets = data.brief.task.names("targets")
    clocks = np.asarray([e["time"] for e in data.rows])
    if not np.array_equal(clocks, np.broadcast_to(clocks[0], clocks.shape)):
        raise ValueError("A common plotting clock is required")
    masks = np.split(data.measured, data.data.mesh.batch.sizes.cumsum()[:-1])
    if not all(np.array_equal(m, masks[0]) for m in masks):
        raise ValueError("A common plotting mask is required")
    mask = np.flatnonzero(np.r_[True, masks[0]])
    observed = np.array([[e["targets"][n] for n in targets] for e in data.rows])
    return {
        "time": clocks[0].tolist(),
        "index": mask.tolist(),
        "events": [e["trajectory_id"] for e in data.rows],
        "targets": targets,
        "recorded": packed(observed[:, :, mask]),
    }


def fitted(t: training.Training, record: dict) -> np.ndarray:
    """Re-simulate without optimizing and compare every loss on the observation mask."""
    r = record["result"]
    model = graph.restore(t.brief, record["option"]["model"])
    field = integrate.Field.build(t.brief, model)
    x, audit = fit.check(field, t.data.mesh, np.asarray(r["theta"]))
    if r["issues"] or audit["issues"]:
        raise ValueError("Ineligible model for display")
    y = x[: len(t.brief.y)]
    scores = t.loss(y)
    for k in ("loss", "per_target", "per_event"):
        if not np.allclose(scores[k], r[k], rtol=1e-8, atol=1e-11):
            raise ValueError("Display simulation differs from the scored trajectory")
    names = t.brief.task.names("targets")
    events = t.data.mesh.outputs(x, [integrate.inputs(e) for e in t.rows], names)
    return np.asarray([[e[n] for n in names] for e in events])


def pool(s: sources.Records, key: str) -> dict:
    """Verify the authenticated archive and exact initial conditions before plotting."""
    meta = s.curves[key]
    t = training.receive(s.root / "packets" / meta["token"])
    settings = schedules(t)
    if meta["targets"] != settings["targets"] or meta["events"] != settings["events"]:
        raise ValueError("Display layout changed")
    ys = {}
    starts = np.array([[e["targets"][n][0] for n in meta["targets"]] for e in t.rows])
    for slot in sorted(meta["fits"]):
        a = s.values(key, slot)
        if a.shape[-1] != len(settings["time"]) or not np.array_equal(
            a[:, :, 0], starts
        ):
            raise ValueError("Cannot match curves for display")
        ys[slot] = packed(a)
    return settings | {"predicted": ys}


def payload(obj: object) -> str:
    """Inert compressed data, local to the report. Omit times and platform bytes."""
    raw = json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )
    data = gzip.compress(raw.encode("utf8"), compresslevel=5, mtime=0)
    return base64.b64encode(data[:9] + bytes([255]) + data[10:]).decode("ascii")
