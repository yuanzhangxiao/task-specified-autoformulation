"""T2 model whose basal insulin production falls when predicted glucose is low."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from scripts import t2_basal_equilibrium_fits as basal
from scripts import t2_meal_revision_fits as ode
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
FAMILIES = ("basal", "glucose_suppression")
GAIN = (1.0, 0.0, 30.0)


def fasting_references(rows: list[dict]) -> tuple[dict, dict]:
    """Estimate both shared resting levels on identical fasting training windows."""
    insulin = basal.fasting_calibration(rows)
    glucose_means = {}
    for row in rows:
        key = row["trajectory_id"]
        if key not in insulin["event_means"]:
            continue
        t = np.asarray(row["time"], dtype=float)
        glucose = ode._vector(row, "targets", "Gp")
        if np.any(glucose < 0):
            raise ValueError("Fasting plasma glucose must be nonnegative")
        duration = insulin["window_minutes"]
        left = t[-1] - duration
        keep = t > left
        times = np.r_[left, t[keep]]
        values = np.r_[np.interp(left, t, glucose), glucose[keep]]
        glucose_means[key] = float(np.trapezoid(values, times) / duration)
    return insulin, {
        "window_minutes": insulin["window_minutes"],
        "event_means": glucose_means,
        "fasting_glucose": float(np.median(list(glucose_means.values()))),
    }


def _curves(
    p: dict, stats: dict, f: ode._Forcing, basal_level: float, fasting_glucose: float
) -> np.ndarray:
    """Propagate dense causal drives with the parent's linear-input lag integrator."""
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    meal = ode._lag(f.meal, np.zeros_like(f.g0), np.exp(p["log_tau_meal"]), f.dt)
    g_drive = gm + gs * (
        p["g_offset"] + p["g_tissue"] * f.gt + p["g_egp"] * f.egp + p["g_meal"] * meal
    )
    gp = ode._lag(np.maximum(g_drive, 0), f.g0, np.exp(p["log_tau_glucose"]), f.dt)
    z_gp = (gp - gm) / gs
    h = im + ins * (
        p["i_offset"]
        + p["i_egp"] * f.egp
        + p["i_meal"] * f.meal
        + p["i_infusion"] * f.infusion
        + p["i_glucose"] * z_gp
    )
    deficit = np.maximum((fasting_glucose - gp) / gs, 0)
    resting_drive = basal_level * np.exp(-p["suppression_gain"] * deficit)
    insulin = ode._lag(
        np.maximum(resting_drive, h), f.i0, np.exp(p["log_tau_insulin"]), f.dt
    )
    action = ode._lag(
        (insulin - im) / ins, (f.i0 - im) / ins, np.exp(p["log_tau_action"]), f.dt
    )
    disposal = (
        um
        - stats["Uii"][0]
        + us
        * (
            p["d_offset"]
            + p["d_glucose"] * z_gp
            + p["d_tissue"] * f.gt
            + p["d_action"] * action
        )
    )
    return np.stack((gp, insulin, f.uii + np.maximum(disposal, 0)), axis=-1)[
        :, :: f.substeps
    ]


def fit(
    rows: list[dict], family: str, start: int, budget: int, *, substeps: int = 2
) -> dict:
    """Joint training fit under the parent's actual residual evaluation cap."""
    if family == "basal":
        return basal.fit(rows, family, start, budget, substeps=substeps)
    if family != "glucose_suppression":
        raise ValueError(f"Unknown family {family!r}")
    if type(start) is not int or start < 0 or type(budget) is not int or budget < 1:
        raise ValueError("Require nonnegative start and positive fitting budget")
    insulin_ref, glucose_ref = fasting_references(rows)
    level, glucose = insulin_ref["basal_level"], glucose_ref["fasting_glucose"]
    stats = ode._normalizers(rows)
    forcing = ode._forcing(rows, stats, substeps)
    scales = np.asarray([stats[n][1] for n in TARGETS])
    actual = np.asarray([[ode._vector(r, "targets", n) for n in TARGETS] for r in rows])
    actual = actual.transpose(0, 2, 1)
    spec = ode.parameter_spec("recovery") | {"suppression_gain": GAIN}
    x0, lo, hi = np.asarray(list(spec.values())).T
    if start:
        # The shared coordinates receive exactly the control's normal draws.
        rng = np.random.default_rng(start)
        x0[:-1] = np.clip(
            x0[:-1] + rng.normal(0, 0.55, len(x0) - 1), lo[:-1] + 1e-6, hi[:-1] - 1e-6
        )
    calls, best_loss, best_x = 0, np.inf, None

    def residual(x: np.ndarray) -> np.ndarray:
        nonlocal calls, best_loss, best_x
        if calls >= budget:
            raise ode._Ceiling
        calls += 1
        pred = _curves(dict(zip(spec, x, strict=True)), stats, forcing, level, glucose)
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
            method="trf",
            tr_solver="exact",
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
            max_nfev=budget,
        )
        status = "converged" if result.success else "evaluation_limit"
    except ode._Ceiling:
        status = "evaluation_limit"
    if best_x is None:
        raise RuntimeError("No finite qualified numerical iterate within the allowance")
    return {
        "family": family,
        "parameters": dict(zip(spec, map(float, best_x), strict=True)),
        "normalizers": stats,
        "scales": dict(zip(TARGETS, scales.tolist(), strict=True)),
        "qualified": True,
        "start": start,
        "budget": budget,
        "nfev": calls,
        "status": status,
        "training_nmse": best_loss,
        "substeps": substeps,
        "fit_ids": [r["trajectory_id"] for r in rows],
        "basal_level": level,
        "basal_calibration": insulin_ref,
        "fasting_glucose": glucose,
        "glucose_calibration": glucose_ref,
    }


def predict(
    endpoint: dict, row: dict, *, substeps: int | None = None
) -> dict[str, np.ndarray]:
    """Forecast from exogenous channels and the two public initial measurements."""
    if endpoint["family"] == "basal":
        return basal.predict(endpoint, row, substeps=substeps)
    p = endpoint["parameters"]
    keys = ode.parameter_spec("recovery").keys() | {"suppression_gain"}
    if endpoint["family"] != "glucose_suppression" or set(p) != keys:
        raise ValueError("Unexpected undershoot family or parameter vector")
    if (
        not np.isfinite(list(p.values())).all()
        or not GAIN[1] <= p["suppression_gain"] <= GAIN[2]
    ):
        raise ValueError("Require finite parameters and a valid suppression gain")
    level, glucose = endpoint["basal_level"], endpoint["fasting_glucose"]
    if min(level, glucose) < 0 or not np.isfinite([level, glucose]).all():
        raise ValueError("Require finite nonnegative fasting levels")
    stats = endpoint["normalizers"]
    grid = endpoint["substeps"] if substeps is None else substeps
    values = _curves(p, stats, ode._forcing([row], stats, grid), level, glucose)[0]
    return dict(zip(TARGETS, values.T, strict=True))


def equations(family: str) -> dict:
    """Export the full original equations with the revised production term."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}")
    model = basal.equations("basal")
    if family == "glucose_suppression":
        model["definitions"].update(
            {
                "B_G": "B*exp(-suppression_gain*pos((Gstar-Gp)/sd_Gp))",
                "Gstar": "endpoint.fasting_glucose in mg/kg",
            }
        )
        model["differential"]["I"] = model["differential"]["I"].replace(
            "max(B,", "max(B_G,"
        )
    model["solver"] = "scripts.t2_insulin_undershoot_fits.predict(endpoint, row)"
    return model
