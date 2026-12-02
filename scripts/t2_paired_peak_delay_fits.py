"""Fit two five-state meal-response ODEs that place one extra lag differently."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts import run_t2_sequence_revision as sequence
from scripts import t2_meal_revision_fits as ode

FAMILIES = ("control", "appearance_control", "absorption", "secretion")
DELAY_SPEC = (np.log(18.0), np.log(1.0), np.log(180.0))
# In the loss, a ten-minute timing error counts as 0.15 fitting standard deviations.
PEAK_MINUTES = 10.0
TIMING_WEIGHT = 0.15
TEMPERATURE_FRACTION = 0.05
FEATURE_WEIGHT = 0.5


def parameter_spec(family: str) -> dict:
    """Free all inherited coefficients except the parent's fixed suppression gain."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown delay hypothesis {family!r}")
    spec = ode.parameter_spec("recovery")
    if family in ("absorption", "secretion"):
        spec["log_tau_delay"] = DELAY_SPEC
    return spec


def equations(family: str) -> dict:
    """Describe the forecast equations; drive coefficients use fit-event scales."""
    parameter_spec(family)
    paths = {
        "control": ("M", "i_meal*r + i_glucose*z", None),
        "appearance_control": ("M", "i_meal*M + i_glucose*z", None),
        "absorption": ("A", "i_meal*A + i_glucose*z", "tau_delay*A' = M-A; A(0)=0"),
        "secretion": (
            "M",
            "S",
            "tau_delay*S' = i_meal*M + i_glucose*z-S; S(0)=i_glucose*z(0)",
        ),
    }
    g_meal, stim, extra = paths[family]
    return {
        "coordinates": "r and v are meal and insulin infusion scaled about zero; "
        "z=(Gp-muG)/sdG; T,E are standardized supplied Gt,EGP",
        "meal": "tau_meal*M'=r-M; M(0)=0",
        "extra_state": extra,
        "glucose": f"tau_glucose*Gp'=[muG+sdG*(g_offset+g_tissue*T+g_egp*E"
        f"+g_meal*{g_meal})]_+ - Gp",
        "insulin": f"tau_insulin*I'=max(B*exp(-[(Gfast-Gp)/sdG]_+), "
        f"muI+sdI*(i_offset+i_egp*E+i_infusion*v+{stim})) - I",
        "action": "tau_action*X'=(I-muI)/sdI-X; X(0)=(I(0)-muI)/sdI",
        "disposal": "U=Uii+[muU-muUii+sdU*(d_offset+d_glucose*z+d_tissue*T"
        "+d_action*X)]_+",
        "initials": "Observed Gp(0), I(0); B and Gfast from fasting fit events",
    }


def _curves(
    family: str, p: dict, ref: dict, f: ode._Forcing, bypass_delay: bool = False
) -> np.ndarray:
    """Propagate glucose, insulin and utilization from supplied inputs and initials."""
    stats = ref["normalizers"]
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    zero = np.zeros_like(f.g0)
    meal = ode._lag(f.meal, zero, np.exp(p["log_tau_meal"]), f.dt)
    appearance = meal
    if family == "absorption" and not bypass_delay:
        appearance = ode._lag(meal, zero, np.exp(p["log_tau_delay"]), f.dt)
    g_drive = gm + gs * (
        p["g_offset"]
        + p["g_tissue"] * f.gt
        + p["g_egp"] * f.egp
        + p["g_meal"] * appearance
    )
    gp = ode._lag(np.maximum(g_drive, 0), f.g0, np.exp(p["log_tau_glucose"]), f.dt)
    z = (gp - gm) / gs
    stimulus = p["i_meal"] * (f.meal if family == "control" else appearance)
    stimulus = stimulus + p["i_glucose"] * z
    if family == "secretion" and not bypass_delay:
        stimulus = ode._lag(
            stimulus, p["i_glucose"] * z[:, 0], np.exp(p["log_tau_delay"]), f.dt
        )
    supply = im + ins * (
        p["i_offset"] + p["i_egp"] * f.egp + p["i_infusion"] * f.infusion + stimulus
    )
    floor = ref["basal_level"] * np.exp(
        -np.maximum((ref["fasting_glucose"] - gp) / gs, 0)
    )
    insulin = ode._lag(
        np.maximum(supply, floor), f.i0, np.exp(p["log_tau_insulin"]), f.dt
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
            + p["d_glucose"] * z
            + p["d_tissue"] * f.gt
            + p["d_action"] * action
        )
    )
    return np.stack((gp, insulin, f.uii + np.maximum(disposal, 0)), axis=-1)[
        :, :: f.substeps
    ]


def _forcing(ref: dict, rows: list[dict], substeps: int) -> ode._Forcing:
    """Expose complete supplied inputs and only the two permitted target initials."""
    f = ode._forcing(
        [sequence.forecast_inputs(r) for r in rows], ref["normalizers"], substeps
    )
    if np.any(f.meal < 0) or np.any(f.infusion < 0):
        raise ValueError("Require nonnegative meal and administered insulin rates")
    return f


def predict(
    endpoint: dict,
    row: dict,
    *,
    substeps: int | None = None,
    bypass_delay: bool = False,
) -> dict[str, np.ndarray]:
    """Forecast with a fitted or bypassed lag at fixed coefficients."""
    family, p, ref = endpoint["family"], endpoint["parameters"], endpoint["reference"]
    spec = parameter_spec(family)
    if set(p) != set(spec) or any(
        not lo <= p[k] <= hi for k, (_, lo, hi) in spec.items()
    ):
        raise ValueError("Invalid delay coefficients")
    n = ref["substeps"] if substeps is None else substeps
    pred = _curves(family, p, ref, _forcing(ref, [row], n), bypass_delay)[0]
    if not np.isfinite(pred).all() or np.min(pred) < -1e-10:
        raise ValueError("Invalid delayed trajectory")
    return dict(zip(ode.TARGETS, pred.T, strict=True))


@dataclass(frozen=True)
class MealFeatures:
    """Peak-time proxy and insulin shape measurements on the fitting events."""

    events: np.ndarray
    onset: np.ndarray
    postmeal: np.ndarray
    time: np.ndarray
    temperature: np.ndarray
    observed_timing: np.ndarray
    observed_insulin: np.ndarray
    late: int

    @classmethod
    def from_fit(cls, rows: list[dict], observed: np.ndarray, scales: np.ndarray):
        times = np.asarray(rows[0]["time"], dtype=float)
        meal = np.array([ode._vector(r, "inputs", ode.MEAL) for r in rows])
        events = np.flatnonzero(np.any(meal > 0, axis=1))
        if not len(events):
            return None
        onset = np.maximum(0, np.argmax(meal[events] > 0, axis=1) - 1)
        postmeal = np.arange(len(times))[None, :] >= onset[:, None]
        ys = observed[events, :, :2]
        spread = np.max(np.where(postmeal[..., None], ys, -np.inf), axis=1) - np.min(
            np.where(postmeal[..., None], ys, np.inf), axis=1
        )
        temp = np.maximum(TEMPERATURE_FRACTION * spread, 1e-4 * scales[:2])
        late = int(np.argmin(abs(times - (times[-1] - 60))))
        return cls(
            events,
            onset,
            postmeal,
            times,
            temp,
            cls._soft_times(ys, postmeal, times, temp),
            cls._insulin(ys[..., 1], postmeal, onset, late),
            late,
        )

    @staticmethod
    def _soft_times(y, postmeal, time, temp):
        masked = np.where(postmeal[..., None], y, -np.inf)
        weights = np.exp(
            (masked - masked.max(axis=1, keepdims=True)) / temp[:, None, :]
        )
        return np.einsum("ntk,t->nk", weights, time) / weights.sum(axis=1)

    @staticmethod
    def _insulin(insulin, postmeal, onset, late):
        rise = np.max(np.where(postmeal, insulin, -np.inf), axis=1)
        rise = rise - insulin[np.arange(len(insulin)), onset]
        return np.stack(
            (rise, insulin[:, -1], insulin[:, -1] - insulin[:, late]), axis=1
        )

    def residuals(self, forecast: np.ndarray, insulin_scale: float) -> tuple:
        y = forecast[self.events, :, :2]
        dt = (
            self._soft_times(y, self.postmeal, self.time, self.temperature)
            - self.observed_timing
        )
        # A common shift affects absolute timing; a differential shift affects the lag.
        delta = np.c_[dt, dt[:, 1] - dt[:, 0]]
        feat = self._insulin(y[..., 1], self.postmeal, self.onset, self.late)
        return (
            TIMING_WEIGHT * delta.ravel() / (PEAK_MINUTES * np.sqrt(delta.size)),
            FEATURE_WEIGHT
            * (feat - self.observed_insulin).ravel()
            / (insulin_scale * np.sqrt(feat.size)),
        )


def fit(reference: dict, rows: list[dict], family: str, *, budget: int = 1200) -> dict:
    """Fit with a common residual budget, including numerical Jacobian evaluations."""
    spec = parameter_spec(family)
    ids = [r["trajectory_id"] for r in rows]
    ref = reference["parent"]
    if (
        reference["choice"] is not None
        or reference.get("calibration") is not None
        or ref["family"] != "glucose_suppression"
        or ref["parameters"]["suppression_gain"] != 1
        or not ids
        or len(set(ids)) != len(ids)
        or set(ids) != set(ref["fit_ids"])
        or any(not s.startswith("train_") for s in ids)
    ):
        raise ValueError(
            "Require pulse-free parent and identical unique training cohort"
        )
    if type(budget) is not int or budget < 1:
        raise ValueError("Require positive residual budget")
    forcing = _forcing(ref, rows, ref["substeps"])
    observed = np.array(
        [[ode._vector(r, "targets", name) for name in ode.TARGETS] for r in rows]
    ).transpose(0, 2, 1)
    scales = np.array([ref["scales"][k] for k in ode.TARGETS])
    features = MealFeatures.from_fit(rows, observed, scales)
    x0 = np.asarray([ref["parameters"].get(k, v[0]) for k, v in spec.items()])
    _, lo, hi = np.asarray(list(spec.values())).T
    best, best_x, calls = np.inf, x0.copy(), 0

    def residual(x):
        nonlocal best, best_x, calls
        if calls >= budget:
            raise ode._Ceiling
        calls += 1
        p = dict(zip(spec, x, strict=True))
        y = _curves(family, p, ref, forcing)
        err = ((y[:, 1:] - observed[:, 1:]) / scales).ravel()
        loss = err / np.sqrt(err.size)
        if features is not None:
            loss = np.concatenate((loss, *features.residuals(y, scales[1])))
        value = float(loss @ loss)
        if value < best:
            best, best_x = value, x.copy()
        return loss

    try:
        result = least_squares(
            residual, x0, bounds=(lo, hi), max_nfev=budget, method="trf"
        )
        status = "converged" if result.success else "evaluation_limit"
    except ode._Ceiling:
        status = "evaluation_limit"
    if not np.isfinite(best):
        raise ValueError("No finite fitted delay model")
    return {
        "family": family,
        "reference": ref,
        "parameters": dict(zip(spec, best_x.tolist(), strict=True)),
        "fit_ids": ids,
        "nfev": calls,
        "budget": budget,
        "status": status,
        "objective": best,
    }
