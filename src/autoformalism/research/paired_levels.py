"""Separate errors shared across a training pair from errors in its difference."""

from __future__ import annotations

import numpy as np


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def decompose(observed: np.ndarray, predicted: np.ndarray) -> dict:
    """Measure errors for equally weighted samples, exposed row first.

    Relative errors use each signal's own RMS, never a pooled target scale.
    Undefined summaries stay missing, including shares for a perfect fit.
    """
    y, yhat = (np.asarray(v, dtype=float) for v in (observed, predicted))
    if (
        y.shape != yhat.shape
        or y.ndim != 2
        or y.shape[0] != 2
        or not y.size
        or not np.isfinite(y).all()
        or not np.isfinite(yhat).all()
    ):
        raise ValueError("Expected two aligned finite series per panel")
    errors = yhat - y
    level = _rms(errors)
    change = _rms(errors[0] - errors[1])
    common = _rms(errors.mean(axis=0))
    scale = _rms(y)
    delta_scale = _rms(y[0] - y[1])
    return {
        "samples": y.shape[1],
        "level_rmse": level,
        "change_rmse": change,
        "common_rmse": common,
        "common_share": (common / level) ** 2 if level else None,
        "relative_level_rmse": level / scale if scale else None,
        "relative_change_rmse": change / delta_scale if delta_scale else None,
        "error_correlation": (
            float(np.corrcoef(errors)[0, 1]) if np.all(np.ptp(errors, axis=1)) else None
        ),
    }


def assess(curves: list[dict], pair: dict) -> dict:
    """Score *every* measured channel over the same observed response window."""
    by_id = {r["trajectory_id"]: r for r in curves}
    ids = pair["on"], pair["off"]
    if (
        len(by_id) != len(curves)
        or not all(k.startswith("train_") for k in by_id)
        or len(set(ids)) != 2
        or not set(ids) <= set(by_id)
    ):
        raise ValueError("Expected distinct verified training events")
    rows = [by_id[k] for k in ids]
    t = np.asarray(rows[0]["time"], dtype=float)
    start = pair["start"]
    names = rows[0]["observed"].keys()
    if (
        t.ndim != 1
        or not np.array_equal(t, rows[1]["time"])
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or type(start) is not int
        or not 0 <= start < len(t)
        or pair["target"] not in names
        or any(r[k].keys() != names for r in rows for k in ("observed", "predicted"))
    ):
        raise ValueError("Inconsistent pair grid or channels")
    peak = start + int(
        np.argmax(
            abs(
                np.subtract(
                    rows[0]["observed"][pair["target"]],
                    rows[1]["observed"][pair["target"]],
                )[start:]
            )
        )
    )
    if t[peak] != pair["peak_time"]:
        raise ValueError("Changed observed peak time")
    result = {}
    for name in sorted(names):
        y, yhat = (
            np.asarray([row[key][name] for row in rows], dtype=float)
            for key in ("observed", "predicted")
        )
        if y.shape != (2, len(t)) or yhat.shape != y.shape:
            raise ValueError("Response lengths differ from time grid")
        result[name] = decompose(y[:, start:], yhat[:, start:]) | {
            "observed_at_focal_peak": float(y[0, peak] - y[1, peak]),
            "predicted_at_focal_peak": float(yhat[0, peak] - yhat[1, peak]),
        }
    return result
