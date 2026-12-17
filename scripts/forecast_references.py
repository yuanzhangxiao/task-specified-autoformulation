"""Numerical references for whole-event forecasts on regular time grids.

Each target has an independent stable ARX(1) model. Fit the transition from
measured training levels, then recurse on predictions from the initial level.
The previous-measurement calculation has access to extra observations and is
only a one-step diagnostic. Neither reference certifies mechanism compliance.
"""

from __future__ import annotations

from math import nextafter

import numpy as np

from autoformalism.research.trajectory_function_fitting import _rows
from autoformalism.search.topology_compatibility import CompleteTrajectory
from autoformalism.staged_topology import content_hash

_PROTOCOL = "stable-arx-reference-1"
_GROUPS = ("inputs", "auxiliaries", "covariates")


def _design(row: CompleteTrajectory, step: float) -> np.ndarray:
    """Use only supplied signals at the left endpoint of each interval."""
    intervals = np.diff(row.time)
    if (
        not np.isfinite(step)
        or step <= 0
        or not np.allclose(intervals, step, rtol=1e-9, atol=0)
    ):
        raise ValueError("Reference requires a common regular grid")
    columns = []
    for role in _GROUPS:
        group = getattr(row, role)
        for key in sorted(group):
            if role == "covariates":
                columns.append(np.full(len(intervals), group[key]))
            else:
                columns.append(group[key][:-1])
    return np.column_stack(columns) if columns else np.empty((len(intervals), 0))


def _regression(
    levels: list[tuple[float, ...]], x: np.ndarray, weights: np.ndarray
) -> dict:
    """Constrain the sole autoregressive coefficient and profile the rest."""
    lag = np.concatenate([v[:-1] for v in levels])
    nxt = np.concatenate([v[1:] for v in levels])
    # Standardize the lag so that singular-value truncation is insensitive to units.
    anchor = lag[0]
    span = np.ptp(lag) or 1.0
    design = np.column_stack(((lag - anchor) / span, x))
    beta = np.linalg.lstsq(
        design * weights[:, None], (nxt - anchor) * weights, rcond=None
    )[0]
    a = float(beta[0] / span)
    if abs(a) >= 1:
        # The residual loss after minimizing over the other coefficients is
        # convex quadratic in a, so this boundary gives a constrained optimum.
        a = float(np.copysign(nextafter(1.0, 0.0), a))
        other = np.linalg.lstsq(
            x * weights[:, None], (nxt - a * lag) * weights, rcond=None
        )[0]
    else:
        other = beta[1:]
        other[0] += (1 - a) * anchor
    if not np.isfinite(other).all() or not abs(a) < 1:
        raise ValueError("Unusable reference coefficients")
    return {"lag": a, "coefficients": other.tolist()}


def fit(train: list[dict]) -> dict:
    """Fit one shared transition per target with equal total weight per event."""
    rows = sorted(_rows(train, "train"), key=lambda r: r.trajectory_id)
    first = rows[0]
    if not first.targets:
        raise ValueError("At least one target is required")
    step = first.time[1] - first.time[0]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            blocks = [_design(row, step) for row in rows]
            x = np.vstack(blocks)
            weights = np.concatenate([np.full(len(b), len(b) ** -0.5) for b in blocks])
            offset, span = x[0], np.ptp(x, axis=0)
            # Constant columns become zero, leaving the intercept identifiable.
            span[span == 0] = 1
            design = np.column_stack((np.ones(len(x)), (x - offset) / span))
            equations = {
                k: _regression([r.targets[k] for r in rows], design, weights)
                for k in sorted(first.targets)
            }
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("Numerical failure fitting reference") from exc
    model = {
        "protocol": _PROTOCOL,
        "step": step,
        "layout": {k: sorted(getattr(first, k)) for k in _GROUPS},
        "offset": offset.tolist(),
        "span": span.tolist(),
        "equations": equations,
        "training_sha256": content_hash([r.model_dump(mode="json") for r in rows]),
    }
    return model | {"artifact_sha256": content_hash(model)}


def predict(model: dict, signals: dict) -> dict[str, list[float]]:
    """Forecast a complete event from the integrated initial-only interface."""
    if model.get("protocol") != _PROTOCOL or model.get(
        "artifact_sha256"
    ) != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"}):
        raise ValueError("Expected a sealed reference model")
    if (
        signals.keys() != {"time", "initial", *_GROUPS}
        or signals["initial"].keys() != model["equations"].keys()
        or any(sorted(signals[k]) != model["layout"][k] for k in _GROUPS)
    ):
        raise ValueError("Provide only matching initial readings and supplied channels")
    (row,) = _rows(
        [
            {
                "trajectory_id": "train_reference",
                "time": signals["time"],
                **{k: signals[k] for k in _GROUPS},
                "targets": {
                    k: [v] * len(signals["time"]) for k, v in signals["initial"].items()
                },
            }
        ],
        "train",
    )
    paths = {}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            x = (_design(row, model["step"]) - model["offset"]) / model["span"]
            design = np.column_stack((np.ones(len(x)), x))
            for target, eq in model["equations"].items():
                y = np.empty(len(row.time))
                y[0] = row.targets[target][0]
                for i, forcing in enumerate(design @ eq["coefficients"]):
                    y[i + 1] = eq["lag"] * y[i] + forcing
                if not np.isfinite(y).all():
                    raise ValueError("Nonfinite reference forecast")
                paths[target] = y.tolist()
    except FloatingPointError as exc:
        raise ValueError("Numerical failure during reference forecast") from exc
    return paths


def one_step_previous(observed: dict[str, list[float]]) -> dict[str, list[float]]:
    """Repeat the previous measurement. The first entry is unscored."""
    if not observed or any(
        len(v) < 2 or not np.isfinite(v).all() for v in observed.values()
    ):
        raise ValueError("Expected finite observed series")
    return {k: [v[0], *v[:-1]] for k, v in observed.items()}
