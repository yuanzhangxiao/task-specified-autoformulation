"""Five-state T2 forecasts with meal stimulation on the basal insulin branch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts import t2_paired_peak_delay_fits as base
from scripts import t2_peak_order_continuation as peak

FAMILIES = ("absorption", "secretion")
DRIVES = ("gated", "additive")
FIRST_WINDOW_MINUTES = 120.0
FIRST_RISE_WEIGHT = 0.15  # one rise tolerance counts like a ten-minute timing error


def _check_modes(family: str, drive: str) -> None:
    if family not in FAMILIES or drive not in DRIVES:
        raise ValueError(f"Unknown delay family or insulin drive: {family}, {drive}")


def equations(family: str, drive: str) -> dict:
    """Describe the fit law in its original coordinates, retaining five ODE states."""
    _check_modes(family, drive)
    eq = base.equations(family)
    stimulus = "i_meal*A + i_glucose*z" if family == "absorption" else "S"
    appearance = "A" if family == "absorption" else "M"
    eq["basal"] = "B=basal_level*exp(-[(Gfast-Gp)/sdG]_+)"
    eq["stimulated"] = f"H=muI+sdI*(i_offset+i_egp*E+i_infusion*v+{stimulus})"
    if drive == "gated":
        eq["insulin"] = "tau_insulin*I'=max(B,H)-I"
    else:
        eq["basal_meal_stimulation"] = f"J=sdI*i_meal*{appearance}"
        eq["insulin"] = "tau_insulin*I'=max(B+J,H)-I"
    return eq


def _curves(family, drive, p, ref, forcing):
    """Use the original stimulated branch and propagate a graded basal branch."""
    if drive == "gated":
        return base._curves(family, p, ref, forcing)
    stats = ref["normalizers"]
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    f = forcing
    zero = np.zeros_like(f.g0)
    appearance = base.ode._lag(f.meal, zero, np.exp(p["log_tau_meal"]), f.dt)
    if family == "absorption":
        appearance = base.ode._lag(appearance, zero, np.exp(p["log_tau_delay"]), f.dt)
    g_drive = gm + gs * (
        p["g_offset"]
        + p["g_tissue"] * f.gt
        + p["g_egp"] * f.egp
        + p["g_meal"] * appearance
    )
    gp = base.ode._lag(np.maximum(g_drive, 0), f.g0, np.exp(p["log_tau_glucose"]), f.dt)
    z = (gp - gm) / gs
    meal_stimulus = p["i_meal"] * appearance
    stimulus = meal_stimulus + p["i_glucose"] * z
    if family == "secretion":
        # S still filters the combined meal and glucose signal. The basal branch
        # responds to M directly, so a separate meal-only filter is unnecessary.
        stimulus = base.ode._lag(
            stimulus, p["i_glucose"] * z[:, 0], np.exp(p["log_tau_delay"]), f.dt
        )
    supply = im + ins * (
        p["i_offset"] + p["i_egp"] * f.egp + p["i_infusion"] * f.infusion + stimulus
    )
    basal = ref["basal_level"] * np.exp(
        -np.maximum((ref["fasting_glucose"] - gp) / gs, 0)
    )
    production = np.maximum(basal + ins * meal_stimulus, supply)
    insulin = base.ode._lag(production, f.i0, np.exp(p["log_tau_insulin"]), f.dt)
    action = base.ode._lag(
        (insulin - im) / ins, (f.i0 - im) / ins, np.exp(p["log_tau_action"]), f.dt
    )
    disposal = (
        um
        - stats["Uii"][0]
        + us
        * (
            p["d_offset"]
            + p["d_glucose"] * z
            + p["d_tissue"] * f.gt
            + p["d_action"] * action
        )
    )
    return np.stack((gp, insulin, f.uii + np.maximum(disposal, 0)), axis=-1)[
        :, :: f.substeps
    ]


def _parameters(endpoint: dict) -> tuple:
    spec = base.parameter_spec(endpoint["family"])
    p = endpoint["parameters"]
    if set(p) != set(spec) or any(
        not lo <= p[k] <= hi for k, (_, lo, hi) in spec.items()
    ):
        raise ValueError("Invalid primary coefficients")
    return spec, np.array([p[k] for k in spec], dtype=float)


def predict(endpoint: dict, row: dict, *, substeps: int | None = None) -> dict:
    """Forecast from recorded external inputs, Gp(0) and I(0) only."""
    family, drive, ref = endpoint["family"], endpoint["drive"], endpoint["reference"]
    _check_modes(family, drive)
    _parameters(endpoint)
    n = ref["substeps"] if substeps is None else substeps
    y = _curves(
        family, drive, endpoint["parameters"], ref, base._forcing(ref, [row], n)
    )[0]
    if not np.isfinite(y).all() or np.min(y) < -1e-10:
        raise ValueError("Invalid insulin-drive forecast")
    return dict(zip(base.ode.TARGETS, y.T, strict=True))


def first_meal_interval(row: dict) -> tuple[int, int] | None:
    """Return first pulse window, starting one sample before the first positive rate."""
    t = np.asarray(row["time"], dtype=float)
    meal = base.ode._vector(row, "inputs", base.ode.MEAL)
    if t.shape != meal.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Require increasing sample times matching meal inputs")
    if not np.isfinite(meal).all() or np.any(meal < 0):
        raise ValueError("Require finite nonnegative meal rates")
    active = meal > 0
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    if not starts.size:
        return None
    onsets = np.maximum(starts - 1, 0)
    onset = int(onsets[0])
    end = int(np.searchsorted(t, t[onset] + FIRST_WINDOW_MINUTES, side="right") - 1)
    if len(onsets) > 1:
        end = min(end, int(onsets[1]))
    return onset, end


@dataclass(frozen=True)
class FirstRise:
    """Observed first-meal magnitudes with one normalized residual per meal event."""

    event: np.ndarray
    onset: np.ndarray
    inside: np.ndarray
    truth: np.ndarray
    tolerance: np.ndarray

    @classmethod
    def from_fit(cls, rows: list[dict], observed: np.ndarray) -> FirstRise | None:
        windows = [
            (i, w)
            for i, row in enumerate(rows)
            if (w := first_meal_interval(row)) is not None
        ]
        if not windows:
            return None
        event = np.array([i for i, _ in windows])
        onset, end = np.array([w for _, w in windows]).T
        samples = np.arange(observed.shape[1])
        inside = (onset[:, None] <= samples) & (samples <= end[:, None])
        truth = (
            np.max(np.where(inside, observed[event, :, 1], -np.inf), axis=1)
            - observed[event, onset, 1]
        )
        return cls(event, onset, inside, truth, np.maximum(5.0, 0.1 * truth))

    def residuals(self, forecast: np.ndarray) -> np.ndarray:
        rise = np.max(
            np.where(self.inside, forecast[self.event, :, 1], -np.inf), axis=1
        )
        rise -= forecast[self.event, self.onset, 1]
        return (
            FIRST_RISE_WEIGHT
            * (rise - self.truth)
            / (self.tolerance * np.sqrt(len(rise)))
        )


def fit(endpoint: dict, rows: list[dict], drive: str, *, budget: int = 1200) -> dict:
    """Continue a primary fit with identical loss and budget across drive laws."""
    family, ref = endpoint["family"], endpoint["reference"]
    _check_modes(family, drive)
    ids = [r["trajectory_id"] for r in rows]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or set(ids) != set(endpoint["fit_ids"])
        or set(ids) != set(ref["fit_ids"])
        or any(not i.startswith("train_") for i in ids)
        or "drive" in endpoint
        or "primary_nfev" in endpoint
    ):
        raise ValueError(
            "Require a primary endpoint and its identical unique training cohort"
        )
    if type(budget) is not int or budget < 1:
        raise ValueError("Require positive residual budget")
    spec, x0 = _parameters(endpoint)
    _, lo, hi = np.array(list(spec.values())).T
    forcing = base._forcing(ref, rows, ref["substeps"])
    observed = np.array(
        [[base.ode._vector(r, "targets", k) for k in base.ode.TARGETS] for r in rows]
    ).transpose(0, 2, 1)
    scales = np.array([ref["scales"][k] for k in base.ode.TARGETS])
    features = base.MealFeatures.from_fit(rows, observed, scales)
    groups = peak.contrasts(rows, observed)
    first = FirstRise.from_fit(rows, observed)
    best, best_x, calls = np.inf, x0.copy(), 0
    start_loss = None

    def residual(x):
        nonlocal best, best_x, calls, start_loss
        if calls >= budget:
            raise base.ode._Ceiling
        calls += 1
        y = _curves(family, drive, dict(zip(spec, x, strict=True)), ref, forcing)
        err = ((y[:, 1:] - observed[:, 1:]) / scales).ravel()
        blocks = [err / np.sqrt(err.size)]
        if features is not None:
            blocks.extend(features.residuals(y, scales[1]))
        blocks.extend(peak.order_residuals(groups, y))
        if first is not None:
            blocks.append(first.residuals(y))
        out = np.concatenate(blocks)
        value = float(out @ out)
        if start_loss is None:
            start_loss = value
        if value < best:
            best, best_x = value, x.copy()
        return out

    # Record the exact parent warm start even when a bound is active and scipy
    # moves its first iterate slightly into the interior.
    residual(x0)
    try:
        result = least_squares(
            residual, x0, bounds=(lo, hi), max_nfev=budget, method="trf"
        )
        status = "converged" if result.success else "evaluation_limit"
    except base.ode._Ceiling:
        status = "evaluation_limit"
    if not np.isfinite(best):
        raise ValueError("No finite insulin-drive fit")
    return endpoint | {
        "drive": drive,
        "parameters": dict(zip(spec, best_x.tolist(), strict=True)),
        "fit_ids": ids,
        "budget": budget,
        "nfev": calls,
        "status": status,
        "objective": best,
        "start_objective": start_loss,
        "primary_nfev": endpoint["nfev"],
        "primary_budget": endpoint["budget"],
        "primary_objective": endpoint["objective"],
    }
