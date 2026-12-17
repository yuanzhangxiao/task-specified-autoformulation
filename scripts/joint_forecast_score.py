"""Score omitted training events after sealing each fold's selected model.

The caller must bind the omitted IDs to the fold manifest. No forecast score
is needed to run the constructor or choose an equation inside a fold.
"""

from __future__ import annotations

from math import isclose, isfinite
from statistics import fmean

import numpy as np

from autoformalism.research import discovery_checks, integrated_forecast
from autoformalism.research.trajectory_function_fitting import _rows
from autoformalism.staged_topology import content_hash


def _score_event(model: dict, row: dict) -> dict:
    """Use the identical post-initial loss for a forecast and its reference."""
    observed = row["targets"]
    scales = model["fit"]["scales"]
    if not scales or scales.keys() != observed.keys():
        raise ValueError("Targets differ from the sealed training fold")
    record = {
        "event": row["trajectory_id"],
        "time": row["time"],
        "observed": observed,
        "persistence": {},
    }
    try:
        signals = integrated_forecast.inputs(row)
        (predicted,) = integrated_forecast.predict(model, [signals])
        size = len(row["time"])
        if predicted.keys() != observed.keys() or any(
            np.shape(series) != (size,) or not np.isfinite(series).all()
            for series in predicted.values()
        ):
            raise ValueError("Invalid predicted trajectories")
        reference = {k: [values[0]] * size for k, values in observed.items()}
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            _, record["persistence"] = discovery_checks.error(
                [{"predicted": reference, "observed": observed}], scales
            )
            nmse, per_target = discovery_checks.error(
                [{"predicted": predicted, "observed": observed}], scales
            )
    except (ArithmeticError, ValueError, RuntimeError) as error:
        return record | {
            "status": "failed",
            "reason": str(error),
            "predicted": None,
            "nmse": None,
            "per_target": {},
        }
    return record | {
        "status": "forecast",
        "predicted": predicted,
        "nmse": nmse,
        "per_target": per_target,
    }


def score_fold(model: dict, rows: list[dict]) -> list[dict]:
    """Verify training-only inputs before any rollout and isolate numerical failures."""
    events = _rows(rows, "train")
    if model.get("status") != "selected" or model.get(
        "artifact_sha256"
    ) != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"}):
        raise ValueError("Expected a sealed selected model")
    integrated_forecast._verify(model["contract"], model["spec"], model["fit"])
    return [_score_event(model, e.model_dump(mode="json")) for e in events]


def _validate(rows: list[dict]) -> list[dict]:
    """Accept only unique training events with a common set of scored targets."""
    seen = set()
    forecasts = []
    if not rows:
        raise ValueError("No omitted training events")
    for row in rows:
        event = row.get("event")
        if (
            not isinstance(event, str)
            or not event.startswith("train_")
            or event in seen
        ):
            raise ValueError("Expected unique train event IDs")
        seen.add(event)
        if row.get("status") in ("failed", "abstained"):
            continue
        if row.get("status") != "forecast":
            raise ValueError("Unexpected forecast status")
        losses = row["per_target"]
        baseline = row["persistence"]
        if (
            not losses
            or losses.keys() != baseline.keys()
            or (forecasts and losses.keys() != forecasts[0]["per_target"].keys())
            or any(
                type(x) not in (float, int) or not isfinite(x) or x < 0
                for x in [row["nmse"], *losses.values(), *baseline.values()]
            )
            or not isclose(row["nmse"], fmean(losses.values()), rel_tol=1e-12)
        ):
            raise ValueError("Inconsistent or nonfinite forecast scores")
        forecasts.append(row)
    return forecasts


def summarize(rows: list[dict]) -> dict:
    """Report conditional errors. A missing forecast precludes an overall pass."""
    forecasts = _validate(rows)
    reasons = []
    if len(forecasts) != len(rows):
        reasons.append("incomplete_coverage")
    targets = sorted(forecasts[0]["per_target"]) if forecasts else []
    losses = {k: fmean(r["per_target"][k] for r in forecasts) for k in targets}
    baseline = {k: fmean(r["persistence"][k] for r in forecasts) for k in targets}
    nmse = fmean(losses.values()) if losses else None
    if nmse is not None:
        if nmse > discovery_checks.MEAN_LIMIT:
            reasons.append("mean_nmse_above_limit")
        if any(losses[k] > baseline[k] for k in targets):
            reasons.append("worse_than_persistence")
        if not any(losses[k] < baseline[k] for k in targets):
            reasons.append("no_improvement_over_persistence")
    worst = min(forecasts, key=lambda r: (-r["nmse"], r["event"]), default={})
    return {
        "expected": len(rows),
        "forecasted": len(forecasts),
        "coverage": len(forecasts) / len(rows),
        "nmse": nmse,
        "per_target": losses,
        "persistence": baseline,
        "worst_event": worst.get("event"),
        "worst_nmse": worst.get("nmse"),
        "passed": not reasons,
        "reasons": reasons,
    }
