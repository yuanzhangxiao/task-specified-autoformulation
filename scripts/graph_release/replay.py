"""Score whole events only after decisions are sealed, retaining failures."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from autoformalism.research import discovery_checks, integrated_forecast


def deviations(rows: list[dict]) -> dict[str, float]:
    """Use the population scale of each target from the fitting complement."""
    if not rows:
        raise ValueError("Missing fitting events")
    scales = {
        name: float(np.std(np.concatenate([r["targets"][name] for r in rows])))
        for name in rows[0]["targets"]
    }
    if not scales or not all(d > 0 and np.isfinite(d) for d in scales.values()):
        raise ValueError("No variance scale for this diagnostic")
    return scales


def score(row: dict, route: str, scales: dict, predict: Callable) -> dict:
    """One label-blind call. Domain, solver and value failures remain in the ledger."""
    actual = row["targets"]
    if actual.keys() != scales.keys() or any(
        sd <= 0 or not np.isfinite(sd) for sd in scales.values()
    ):
        raise ValueError("Scoring variables differ from training")
    report = {
        "event": row["trajectory_id"],
        "route": route,
        "per_target": {},
        "persistence": {},
        "nmse": None,
    }
    if route == "abstain":
        return report | {"status": "abstained"}
    if route not in {"original", "warning"}:
        raise ValueError("Unknown route")
    try:
        (forecast,) = predict([integrated_forecast.inputs(row)])
        n = len(row["time"])
        if (
            not isinstance(forecast, dict)
            or forecast.keys() != actual.keys()
            or n < 2
            or any(
                np.shape(v) != (n,) or not np.isfinite(v).all()
                for v in forecast.values()
            )
        ):
            raise ValueError("Malformed forecast")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            ref = {k: [v[0]] * n for k, v in actual.items()}
            nmse, targets = discovery_checks.error(
                [{"observed": actual, "predicted": forecast}], scales
            )
            _, baseline = discovery_checks.error(
                [{"observed": actual, "predicted": ref}], scales
            )
    except (ArithmeticError, ValueError, RuntimeError) as exc:
        return report | {"status": "failed", "reason": str(exc)}
    return report | {
        "status": "forecast",
        "nmse": nmse,
        "per_target": targets,
        "persistence": baseline,
        "predicted": forecast,
    }
