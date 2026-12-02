"""Fit compact insulin equations with early meal and sustained glucose responses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts import t2_additive_meal_drive as prior
from scripts import t2_first_meal_scores as scores
from scripts import t2_first_response_profile as profile
from scripts import t2_paired_peak_delay_fits as base
from scripts import t2_peak_order_continuation as peak

FAMILIES = prior.FAMILIES
DRIVES = (*prior.DRIVES, "glucose", "combined", "superposed")
PHASE_WEIGHT = prior.FIRST_RISE_WEIGHT


def _check_modes(family: str, drive: str) -> None:
    if family not in FAMILIES or drive not in DRIVES:
        raise ValueError(
            f"Unknown delay hypothesis or production law: {family}, {drive}"
        )


def equations(family: str, drive: str) -> dict:
    """Return the exact insulin drive alongside the unchanged four other balances."""
    _check_modes(family, drive)
    if drive in prior.DRIVES:
        return prior.equations(family, drive)
    eq = prior.equations(family, "gated")
    if drive in ("combined", "superposed"):
        eq["meal_stimulation"] = "J=sdI*i_meal*" + (
            "A" if family == "absorption" else "M"
        )
    if drive in ("glucose", "combined"):
        eq["glucose_stimulation"] = "K=sdI*i_glucose*[(Gp-Gp(0))/sdG]_+"
    law = {
        "glucose": "max(B+K,H)",
        "combined": "max(B+J+K,H)",
        "superposed": "max(B,H)+J",
    }
    eq["insulin"] = "tau_insulin*I'=" + law[drive] + "-I"
    return eq


def _curves(
    family: str, drive: str, p: dict, ref: dict, f: base.ode._Forcing
) -> np.ndarray:
    """Integrate the shared glucose, insulin and action balances."""
    if drive in prior.DRIVES:
        return prior._curves(family, drive, p, ref, f)
    stats = ref["normalizers"]
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    lag = base.ode._lag
    zero = np.zeros_like(f.g0)
    appearance = lag(f.meal, zero, np.exp(p["log_tau_meal"]), f.dt)
    if family == "absorption":
        appearance = lag(appearance, zero, np.exp(p["log_tau_delay"]), f.dt)
    glucose_target = gm + gs * (
        p["g_offset"]
        + p["g_tissue"] * f.gt
        + p["g_egp"] * f.egp
        + p["g_meal"] * appearance
    )
    gp = lag(np.maximum(0, glucose_target), f.g0, np.exp(p["log_tau_glucose"]), f.dt)
    z = (gp - gm) / gs
    meal_term = p["i_meal"] * appearance
    stimulus = meal_term + p["i_glucose"] * z
    if family == "secretion":
        stimulus = lag(
            stimulus, p["i_glucose"] * z[:, 0], np.exp(p["log_tau_delay"]), f.dt
        )
    h = im + ins * (
        p["i_offset"] + p["i_egp"] * f.egp + p["i_infusion"] * f.infusion + stimulus
    )
    basal = ref["basal_level"] * np.exp(
        -np.maximum((ref["fasting_glucose"] - gp) / gs, 0)
    )
    j = ins * meal_term
    if drive == "superposed":
        production = np.maximum(basal, h) + j
    else:
        k = ins * p["i_glucose"] * np.maximum((gp - f.g0[:, None]) / gs, 0)
        production = np.maximum(basal + k + (j if drive == "combined" else 0), h)
    insulin = lag(production, f.i0, np.exp(p["log_tau_insulin"]), f.dt)
    action = lag(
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
    return np.stack((gp, insulin, f.uii + np.maximum(0, disposal)), axis=-1)[
        :, :: f.substeps
    ]


def predict(endpoint: dict, row: dict, *, substeps: int | None = None) -> dict:
    """Forecast the targets using supplied forcing and permitted target initials."""
    family, drive, ref = endpoint["family"], endpoint["drive"], endpoint["reference"]
    _check_modes(family, drive)
    prior._parameters(endpoint)
    n = ref["substeps"] if substeps is None else substeps
    y = _curves(
        family, drive, endpoint["parameters"], ref, base._forcing(ref, [row], n)
    )[0]
    if not np.isfinite(y).all() or np.min(y) < -1e-10:
        raise ValueError("Invalid insulin-drive forecast")
    return dict(zip(base.ode.TARGETS, y.T, strict=True))


@dataclass(frozen=True)
class PhaseRises:
    """Four measured insulin excursions within each fitting event's first meal."""

    event: np.ndarray
    onset: np.ndarray
    left: np.ndarray
    right: np.ndarray
    fraction: np.ndarray
    observed: np.ndarray
    tolerance: np.ndarray

    @classmethod
    def from_fit(cls, rows: list[dict], observed: np.ndarray) -> PhaseRises | None:
        entries = []
        for e, row in enumerate(rows):
            t = np.asarray(row["time"], dtype=float)
            window = scores.first_meal_window(t, row["inputs"][base.ode.MEAL])
            if window is None:
                continue
            onset, end = window["onset"], window["end"]
            phase = profile.phase_times(onset, end)
            right = np.searchsorted(t, phase).clip(1, len(t) - 1)
            left = right - 1
            frac = (phase - t[left]) / (t[right] - t[left])
            y = observed[e, :, 1]
            truth = profile.sampled_rises(t, y, onset, phase)
            tol = max(5.0, 0.10 * scores._rise(t, y, onset, end))
            entries.append(
                (e, np.searchsorted(t, onset), left, right, frac, truth, tol)
            )
        if not entries:
            return None
        return cls(*(np.asarray(col) for col in zip(*entries, strict=True)))

    def residuals(self, forecast: np.ndarray) -> np.ndarray:
        """Weight interpolated excursions equally across meals and phases."""
        y = forecast[:, :, 1]
        event = self.event[:, None]
        y0 = y[self.event, self.onset][:, None]
        rise = (
            (1 - self.fraction) * y[event, self.left]
            + self.fraction * y[event, self.right]
            - y0
        )
        return (
            PHASE_WEIGHT
            * ((rise - self.observed) / self.tolerance[:, None]).ravel()
            / np.sqrt(rise.size)
        )


def fit(endpoint: dict, rows: list[dict], drive: str, *, budget: int = 1200) -> dict:
    """Use matched parents, training evidence and residual-call ceilings."""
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
    spec, initial = prior._parameters(endpoint)
    _, lo, hi = np.array(list(spec.values())).T
    forcing = base._forcing(ref, rows, ref["substeps"])
    excited = bool(np.any(forcing.infusion))
    free = np.array([excited or k != "i_infusion" for k in spec])
    observed = np.array(
        [
            [base.ode._vector(row, "targets", k) for k in base.ode.TARGETS]
            for row in rows
        ]
    ).transpose(0, 2, 1)
    scales = np.array([ref["scales"][k] for k in base.ode.TARGETS])
    features = base.MealFeatures.from_fit(rows, observed, scales)
    groups = peak.contrasts(rows, observed)
    first = prior.FirstRise.from_fit(rows, observed)
    phases = PhaseRises.from_fit(rows, observed)
    best, best_x, calls = np.inf, initial.copy(), 0
    start_loss = None

    def residual(free_x: np.ndarray) -> np.ndarray:
        nonlocal best, best_x, calls, start_loss
        if calls >= budget:
            raise base.ode._Ceiling
        calls += 1
        x = initial.copy()
        x[free] = free_x
        y = _curves(family, drive, dict(zip(spec, x, strict=True)), ref, forcing)
        error = ((y[:, 1:] - observed[:, 1:]) / scales).ravel()
        blocks = [error / np.sqrt(error.size)]
        if features is not None:
            blocks.extend(features.residuals(y, scales[1]))
        blocks.extend(peak.order_residuals(groups, y))
        if first is not None:
            blocks.append(first.residuals(y))
        if phases is not None:
            blocks.append(phases.residuals(y))
        out = np.concatenate(blocks)
        value = float(out @ out)
        if start_loss is None:
            start_loss = value
        if value < best:
            best, best_x = value, x
        return out

    x0 = initial[free]
    residual(x0)
    try:
        result = least_squares(
            residual, x0, bounds=(lo[free], hi[free]), max_nfev=budget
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
        "infusion_excited": excited,
        "fixed_parameters": {}
        if excited
        else {"i_infusion": endpoint["parameters"]["i_infusion"]},
        "primary_nfev": endpoint["nfev"],
        "primary_budget": endpoint["budget"],
        "primary_objective": endpoint["objective"],
    }
