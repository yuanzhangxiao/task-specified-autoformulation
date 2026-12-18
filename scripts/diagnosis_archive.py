"""Replay archived training forecasts and probe one readout lag at a time.

The extra filter acts only on the forecast, never on observations or the
underlying equations. Claim labels refer to those original equations.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import integrated_forecast
from scripts import run_joint_mechanisms as study
from scripts import run_specification_evidence as pilot
from scripts.run_integrated_training import _input

LAG_FRACTION = 0.1
LAG_WEIGHT = 0.5


def _expand(time: list, predictions: np.ndarray) -> np.ndarray:
    """Original block followed by one block per output, in the same order.

    For each forecast y let m'=(y-m)/tau and m(0)=y(0). Under linear
    interpolation the discrepancy y-m has the exact recurrence below.
    The lagged prediction mixes y and m with positive weights summing to one.
    Thus the original two-grid maximum discrepancy bounds the filtered gap.
    """
    t = np.asarray(time, float)
    y = np.asarray(predictions, float)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
        or y.ndim != 3
        or not y.size
        or y.shape[1] != len(t)
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite model by time by target predictions")
    tau = LAG_FRACTION * (t[-1] - t[0])
    ratios = np.diff(t) / tau
    decay = np.exp(-ratios)
    ramp = -np.expm1(-ratios) / ratios
    gap = np.zeros_like(y)
    for i, (a, b) in enumerate(zip(decay, ramp, strict=True)):
        gap[:, i + 1] = a * gap[:, i] + b * (y[:, i + 1] - y[:, i])
    blocks = [y]
    for j in range(y.shape[2]):
        block = y.copy()
        block[:, :, j] -= LAG_WEIGHT * gap[:, :, j]
        blocks.append(block)
    return np.concatenate(blocks, axis=0)


def _distances(
    predictions: list[np.ndarray], observed: list[np.ndarray], scales: np.ndarray
) -> np.ndarray:
    """Maximum normalized post-initial RMSE over events and outputs.

    Include the measurements as the last point to score every prediction
    with exactly the norm used for pairwise separation.
    """
    if (
        not predictions
        or scales.ndim != 1
        or not scales.size
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise ValueError("Need forecasts and positive fitting scales")
    n = len(predictions[0])
    distances = np.zeros(n * (n + 1) // 2)
    for y, obs in zip(predictions, observed, strict=True):
        if (
            y.ndim != 3
            or y.shape != (n, len(obs), len(scales))
            or obs.shape != y.shape[1:]
            or len(obs) < 2
        ):
            raise ValueError("Misaligned event predictions and observations")
        values = np.concatenate((y, obs[None]), axis=0)[:, 1:]
        for j, scale in enumerate(scales):
            d = pdist(values[:, :, j]) / (scale * np.sqrt(len(obs) - 1))
            distances = np.maximum(distances, d)
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite forecast distance")
    return squareform(distances)


def _locked(path: Path, key: str) -> dict:
    """Read a sealed stage without ever creating a missing checkpoint."""
    stage = sealed_read(path)
    if stage["upstream"] != key:
        raise ValueError(f"Wrong training plan for {path}")
    return stage["result"]


def load_fold(
    joint: Path, revised: Path, source: Path, label: str, previous: dict, key: str
) -> dict:
    """Reproduce a joint training fold before evaluating the fixed probe."""
    plan = sealed_read(joint / "plan.json")
    if (
        key != plan["artifact_sha256"]
        or plan["archive"] != pilot.LOCK
        or plan["training_only"] is not True
        or label not in plan["folds"]
        or not re.fullmatch(r"[\w-]+/fold-\d+", label)
    ):
        raise ValueError("Expected a locked omitted-training fold")
    model, rows, record = pilot.archive(revised, source, label)
    fitting = record["fitting"]
    events = [row["trajectory_id"] for row in rows]
    if (
        events != fitting["omitted"]
        or not events
        or set(events) & set(fitting["events"])
    ):
        raise ValueError("Omitted training events differ")
    base = {
        "events": events,
        "fitting_events": fitting["events"],
        "choice": record["choice"],
        "diagnostic_only": bool(model and model.get("diagnostic_only")),
    }
    if not model:
        if previous != {"status": "no selected fit"}:
            raise ValueError("Archive abstention changed")
        return base | {
            "status": "no selected fit",
            "targets": [],
            "target_domains": {},
            "scales": {},
            "claims": [],
            "untested": [],
            "variants": [],
            "distances": [],
            "max_grid_gap": None,
        }

    _, train, actual = _input(label.split("/")[0], events)
    if actual != fitting:
        raise ValueError("Fitting complement changed")
    bank = _locked(joint / label / "rivals.json", key)
    if bank != study._construct(model, train):
        raise ValueError("Training rivals differ from the original construction")
    forecasts = _locked(joint / label / "predictions.json", key)
    signals = [integrated_forecast.inputs(r) for r in rows]
    if forecasts != study._predict(model, bank, signals):
        raise ValueError("Archived predictions differ from masked replay")
    summary = [
        d | {"edits": v["edits"], "truth": v["truth"]}
        for d, v in zip(forecasts["diagnostics"], bank["variants"], strict=True)
    ]
    score = _locked(joint / label / "score.json", key)
    if (
        previous
        != score | {"events": events, "choice": base["choice"], "status": "diagnostic"}
        or summary != score["variants"]
        or bank["claims"] != score["claims"]
        or bank["untested"] != score["untested"]
    ):
        raise ValueError("Archived claim or decision changed")

    targets = bank["targets"]
    scales = model["fit"]["scales"]
    expanded = [
        _expand(s["time"], np.asarray(block))
        for s, block in zip(
            signals, zip(*forecasts["predictions"], strict=True), strict=True
        )
    ]
    values = [np.column_stack([r["targets"][k] for k in targets]) for r in rows]
    distances = _distances(expanded, values, np.array([scales[k] for k in targets]))
    variants = [
        {
            "id": v["id"],
            "parent": i,
            "lagged_target": lag,
            "truth": v["truth"],
            "edits": v["edits"],
            "warnings": v["sampled_domain_warnings"],
            "grid_gap": v["grid_gap"],
        }
        for lag in [None, *targets]
        for i, v in enumerate(summary)
    ]
    for v, error in zip(variants, distances[:-1, -1], strict=True):
        v["error"] = float(error)
    return base | {
        "status": "diagnostic",
        "claims": bank["claims"],
        "untested": bank["untested"],
        "targets": targets,
        "target_domains": model["contract"]["target_domains"],
        "scales": scales,
        "variants": variants,
        "distances": distances[:-1, :-1].tolist(),
        "max_grid_gap": max(v["grid_gap"] for v in summary),
    }
