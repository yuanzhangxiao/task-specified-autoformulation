"""Matched T2 fits with one training-calibrated basal insulin concentration."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from scripts import t2_meal_revision_fits as parent
from scripts.export_t2_meal_revision_candidate import equations as parent_equations
from scripts.t2_meal_revision_fits import INFUSION, MEAL, TARGETS, load_rows

__all__ = [
    "FAMILIES",
    "INFUSION",
    "MEAL",
    "TARGETS",
    "equations",
    "fit",
    "load_rows",
    "predict",
]
FAMILIES = ("recovery", "basal")
FASTING_WINDOW = 60.0


def fasting_calibration(rows: list[dict]) -> dict:
    """Estimate the shared level from the final hour of each fasting fit event."""
    if not rows or any(not r["trajectory_id"].startswith("train_") for r in rows):
        raise ValueError("Calibration requires public training events")
    ids = [r["trajectory_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Calibration received a duplicate training event")
    levels = {}
    for row in rows:
        if any(np.any(parent._vector(row, "inputs", n)) for n in (MEAL, INFUSION)):
            continue
        t = np.asarray(row["time"], dtype=float)
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("Fasting calibration requires increasing finite times")
        left = t[-1] - FASTING_WINDOW
        if left < t[0]:
            continue
        insulin = parent._vector(row, "targets", "I")
        if np.any(insulin < 0):
            raise ValueError("Fasting concentration must be nonnegative")
        keep = t > left
        integral = np.trapezoid(
            np.r_[np.interp(left, t, insulin), insulin[keep]], np.r_[left, t[keep]]
        )
        levels[row["trajectory_id"]] = float(integral / FASTING_WINDOW)
    if not levels:
        raise ValueError(
            "Require at least one fasting training event lasting 60 minutes"
        )
    return {
        "window_minutes": FASTING_WINDOW,
        "event_means": levels,
        "basal_level": float(np.median(list(levels.values()))),
    }


def _shift_insulin(stats: dict, forcing: parent._Forcing, level: float) -> tuple:
    """Use J=I-B so the parent's positive drive for J is exactly [h-B]+."""
    if not np.isfinite(level) or level < 0:
        raise ValueError("Basal level must be finite and nonnegative")
    center, scale = stats["I"]
    return stats | {"I": [center - level, scale]}, replace(
        forcing, i0=forcing.i0 - level
    )


def _curves(
    p: dict, shifted_stats: dict, shifted_forcing: parent._Forcing, level: float
):
    # Standardized J in the delay/readout equations equals standardized I.
    values = parent._curves("recovery", p, shifted_stats, shifted_forcing)
    values[:, :, 1] += level
    return values


def fit(
    rows: list[dict], family: str, start: int, budget: int, *, substeps: int = 2
) -> dict:
    """Match the registered joint objective, bounds, starts, and call cap."""
    if family == "recovery":
        return parent.fit(rows, family, start, budget, substeps=substeps)
    if family != "basal":
        raise ValueError(f"Unknown family {family!r}")
    if type(start) is not int or start < 0 or type(budget) is not int or budget < 1:
        raise ValueError("Require nonnegative start and positive fitting budget")
    calibration = fasting_calibration(rows)
    level = calibration["basal_level"]
    stats = parent._normalizers(rows)
    forcing = parent._forcing(rows, stats, substeps)
    shifted_stats, shifted_forcing = _shift_insulin(stats, forcing, level)
    scales = np.array([stats[n][1] for n in TARGETS])
    actual = np.array(
        [[parent._vector(r, "targets", n) for n in TARGETS] for r in rows]
    )
    actual = actual.transpose(0, 2, 1)
    spec = parent.parameter_spec("recovery")
    x0, lo, hi = np.asarray(list(spec.values())).T
    if start:
        rng = np.random.default_rng(start)
        x0 = np.clip(x0 + rng.normal(0, 0.55, len(x0)), lo + 1e-6, hi - 1e-6)
    best_loss, best_x, calls = np.inf, None, 0

    def residual(x: np.ndarray) -> np.ndarray:
        nonlocal best_loss, best_x, calls
        if calls == budget:
            raise parent._Ceiling
        calls += 1
        p = dict(zip(spec, x, strict=True))
        pred = _curves(p, shifted_stats, shifted_forcing, level)
        errors = ((pred[:, 1:] - actual[:, 1:]) / scales).ravel()
        loss = float(np.mean(errors**2))
        if np.isfinite(loss) and np.min(pred) >= -1e-10 and loss < best_loss:
            best_loss, best_x = loss, x.copy()
        return errors

    try:
        result = least_squares(
            residual,
            x0,
            bounds=(lo, hi),
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
            method="trf",
            tr_solver="exact",
            max_nfev=budget,
        )
        status = "converged" if result.success else "evaluation_limit"
    except parent._Ceiling:
        status = "evaluation_limit"
    if best_x is None:
        raise RuntimeError("No finite qualified numerical iterate within the allowance")
    return {
        "family": family,
        "parameters": dict(zip(spec, map(float, best_x), strict=True)),
        "normalizers": stats,
        "scales": dict(zip(TARGETS, scales.tolist(), strict=True)),
        "substeps": substeps,
        "qualified": True,
        "nfev": calls,
        "start": start,
        "budget": budget,
        "status": status,
        "training_nmse": best_loss,
        "fit_ids": [r["trajectory_id"] for r in rows],
        "basal_level": level,
        "basal_calibration": calibration,
    }


def predict(
    endpoint: dict, row: dict, *, substeps: int | None = None
) -> dict[str, np.ndarray]:
    """Forecast all three targets using the recorded basal calibration."""
    if endpoint["family"] == "recovery":
        return parent.predict(endpoint, row, substeps=substeps)
    if endpoint["family"] != "basal" or set(endpoint["parameters"]) != set(
        parent.parameter_spec("recovery")
    ):
        raise ValueError("Unrecognized basal family or parameter vector")
    level = endpoint["basal_level"]
    stats = endpoint["normalizers"]
    grid = endpoint["substeps"] if substeps is None else substeps
    adj_stats, adj_forcing = _shift_insulin(
        stats, parent._forcing([row], stats, grid), level
    )
    out = _curves(endpoint["parameters"], adj_stats, adj_forcing, level)[0]
    return dict(zip(TARGETS, out.T, strict=True))


def equations(family: str) -> dict:
    """Give each fitted endpoint its complete causal ODE and initializer definitions."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}")
    description = parent_equations("recovery")
    if family == "basal":
        description["differential"]["I"] = description["differential"]["I"].replace(
            "= pos(", "= max(B, "
        )
        description["definitions"]["B"] = "endpoint.basal_level in pmol/L"
    description["solver"] = "scripts.t2_basal_equilibrium_fits.predict(endpoint, row)"
    return description
