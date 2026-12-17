"""Assess a complete training panel against a prescribed absolute NMSE ceiling."""

from __future__ import annotations

from math import isfinite

from scripts import joint_forecast_score


def _check_route(row: dict) -> None:
    """Distinguish a declined fit from a selected fit whose rollout failed."""
    if not isinstance(row, dict):
        raise ValueError("Expected a forecast record")
    route = row.get("route")
    if route not in ("original", "warning", "abstain") or (
        (route == "abstain") != (row.get("status") == "abstained")
    ):
        raise ValueError("Invalid forecast route for status")
    if row.get("status") == "forecast":
        if (
            "nmse" not in row
            or not isinstance(row.get("per_target"), dict)
            or not isinstance(row.get("persistence"), dict)
            or any(not isinstance(k, str) or not k for k in row["per_target"])
        ):
            raise ValueError("Missing or malformed forecast scores")
    elif row.get("nmse") is not None or row.get("per_target"):
        raise ValueError("Cannot discard a scored forecast as missing")


def summarize(rows: list[dict], full: bool, *, limit: float = 0.10) -> dict:
    """Judge the frozen procedure, retaining issued-only losses for diagnosis.

    The caller binds one record per omitted event to the split manifest.
    A full-training export is required separately. Warnings are counted on
    successful predictions. Persistence and per-target limits are diagnostics.
    """
    if not isinstance(rows, list) or not isinstance(full, bool):
        raise ValueError("Expected a list of events and a boolean full-fit flag")
    if type(limit) not in (float, int) or not isfinite(limit) or limit < 0:
        raise ValueError("Require a finite nonnegative NMSE limit")
    for row in rows:
        _check_route(row)

    # Reuse the original score validation and weighting. Its relative
    # comparison and verdict have no role in this decision.
    metrics = joint_forecast_score.summarize(rows)
    complete = metrics["forecasted"] == metrics["expected"]
    issued = {
        k: metrics[k]
        for k in ("nmse", "per_target", "persistence", "worst_event", "worst_nmse")
    }
    panel = (
        issued
        if complete
        else {
            "nmse": None,
            "per_target": {},
            "persistence": {},
            "worst_event": None,
            "worst_nmse": None,
        }
    )
    reasons = []
    if not complete:
        reasons.append("incomplete_coverage")
    elif panel["nmse"] > limit:
        reasons.append("mean_nmse_above_limit")
    if not full:
        reasons.append("no_all_training_export")
    above = [k for k, loss in panel["per_target"].items() if loss > limit]
    return {
        "expected": metrics["expected"],
        "forecasted": metrics["forecasted"],
        "coverage": metrics["coverage"],
        "warnings": sum(
            r["status"] == "forecast" and r["route"] == "warning" for r in rows
        ),
        "full": full,
        "limit": limit,
        **panel,
        "issued": issued,
        "passed": not reasons,
        "reasons": reasons,
        "per_target_passed": complete and full and not above,
        "targets_above_limit": above,
    }
