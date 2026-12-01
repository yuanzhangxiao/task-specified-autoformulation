"""Fit a causal two-route meal model while retaining the parent's fasting equations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts import run_t2_sequence_revision as sequence
from scripts import t2_meal_revision_fits as ode

# Both transit times can fall on either side of the original time constant.
# History determines the fraction routed to the second transit compartment.
SPEC = {
    "log_tau_first": (np.log(30), np.log(2), np.log(240)),
    "log_tau_second": (np.log(70), np.log(2), np.log(240)),
    "log_half_history": (np.log(0.5), np.log(0.02), np.log(12)),
    "log_meal_gain": (0.0, -1.5, 1.5),
    "log_tau_secretion": (np.log(32), np.log(2), np.log(180)),
    "early_secretion": (0.0, -12.0, 12.0),
    "late_secretion": (0.0, -12.0, 12.0),
    "glucose_modulation": (0.0, -12.0, 12.0),
    "action_modulation": (0.0, -2.0, 2.0),
}
HISTORY_MIN = 60.0
CHANGE_MIN = 10.0


@dataclass
class Forcing:
    """Densely sampled forecast-time signals and the parent's initial pulse."""

    f: ode._Forcing
    history: np.ndarray
    q_glucose: float | np.ndarray
    q_insulin: float | np.ndarray


def forcing(reference: dict, rows: list[dict], substeps: int) -> Forcing:
    allowed = [sequence.forecast_inputs(row) for row in rows]
    endpoint = reference["parent"]
    if endpoint["family"] != "glucose_suppression":
        raise ValueError("Require the glucose-dependent resting drive")
    f = ode._forcing(allowed, endpoint["normalizers"], substeps)
    if np.any(f.meal < 0):
        raise ValueError("Require a nonnegative supplied meal rate")
    empty = np.zeros_like(f.i0)
    history = ode._lag(f.meal, empty, HISTORY_MIN, f.dt)
    q_glucose, q_insulin = 0.0, 0.0
    if ref := reference["choice"]:
        rev = sequence.generic.Revision(**ref["revision"])
        if rev.source not in sequence.t2_graph()[ref["target"]]["sources"]:
            raise ValueError("Unknown source for the parent initial pulse")
        initials = [
            (r["targets"] | r["inputs"] | r["auxiliaries"])[rev.source][0]
            for r in allowed
        ]
        time = np.linspace(rows[0]["time"][0], rows[0]["time"][-1], f.meal.shape[1])
        q = sequence.generic.pulse_drive(
            rev,
            time,
            initials,
            sequence.generic.Calibration(**reference["calibration"]),
            ref["gain"],
            ref["tau"],
        )
        if ref["target"] == "I":
            q_insulin = q
        elif ref["target"] == "Gp":
            q_glucose = q
        else:
            raise ValueError("Only a parent glucose or insulin pulse is supported")
    return Forcing(f, history, q_glucose, q_insulin)


def curves(reference: dict, p: dict, inputs: Forcing) -> np.ndarray:
    """Propagate conserved meal routing, glucose, insulin, action and disposal."""
    parent = reference["parent"]
    f, z = inputs.f, np.zeros_like(inputs.f.i0)
    old, stats = parent["parameters"], parent["normalizers"]
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    fraction = inputs.history / (np.exp(p["log_half_history"]) + inputs.history)
    first = ode._lag(f.meal * (1 - fraction), z, np.exp(p["log_tau_first"]), f.dt)
    second = ode._lag(f.meal * fraction, z, np.exp(p["log_tau_second"]), f.dt)
    appearance = first + second
    delayed = ode._lag(appearance, z, np.exp(p["log_tau_secretion"]), f.dt)
    g = gm + gs * (
        old["g_offset"]
        + old["g_tissue"] * f.gt
        + old["g_egp"] * f.egp
        + old["g_meal"] * np.exp(p["log_meal_gain"]) * appearance
    )
    gp = ode._lag(
        np.maximum(g, 0) + inputs.q_glucose, f.g0, np.exp(old["log_tau_glucose"]), f.dt
    )
    standardized_gp = (gp - gm) / gs
    centered_gp = (gp - parent["fasting_glucose"]) / gs
    supply = im + ins * (
        old["i_offset"]
        + old["i_egp"] * f.egp
        + old["i_meal"] * f.meal
        + old["i_infusion"] * f.infusion
        + old["i_glucose"] * standardized_gp
        + p["early_secretion"] * appearance
        + p["late_secretion"] * delayed
        + p["glucose_modulation"] * delayed * np.tanh(centered_gp)
    )
    floor = parent["basal_level"] * np.exp(
        -old["suppression_gain"] * np.maximum(-centered_gp, 0)
    )
    insulin = ode._lag(
        np.maximum(supply, floor) + inputs.q_insulin,
        f.i0,
        np.exp(old["log_tau_insulin"]),
        f.dt,
    )
    action = ode._lag(
        (insulin - im) / ins, (f.i0 - im) / ins, np.exp(old["log_tau_action"]), f.dt
    )
    sensitivity = np.exp(p["action_modulation"] * delayed / (1.0 + delayed))
    d = (
        um
        - stats["Uii"][0]
        + us
        * (
            old["d_offset"]
            + old["d_glucose"] * standardized_gp
            + old["d_tissue"] * f.gt
            + old["d_action"] * sensitivity * action
        )
    )
    return np.stack((gp, insulin, f.uii + np.maximum(0, d)), axis=-1)[:, :: f.substeps]


def predict(endpoint: dict, row: dict, *, substeps: int | None = None) -> dict:
    """Forecast the three targets from available forcings and measured initials."""
    p = endpoint["parameters"]
    if (
        endpoint["family"] != "transit"
        or set(p) != set(SPEC)
        or any(
            not np.isfinite(p[k]) or not lo <= p[k] <= hi
            for k, (_, lo, hi) in SPEC.items()
        )
    ):
        raise ValueError("Invalid transit family or coefficients")
    ref = endpoint["reference"]
    n = ref["parent"]["substeps"] if substeps is None else substeps
    out = curves(ref, p, forcing(ref, [row], n))[0]
    if not np.isfinite(out).all() or np.min(out) < -1e-9:
        raise ValueError("Unqualified transit forecast")
    return dict(zip(ode.TARGETS, out.T, strict=True))


def fit(reference: dict, rows: list[dict], *, budget: int = 480) -> dict:
    """Fit the joint trajectories and insulin changes under a hard call cap."""
    keys = [r["trajectory_id"] for r in rows]
    if (
        not rows
        or len(keys) != len(set(keys))
        or any(not k.startswith("train_") for k in keys)
        or set(keys) != set(reference["parent"]["fit_ids"])
    ):
        raise ValueError("Require the parent's identical training cohort")
    if type(budget) is not int or budget < 1:
        raise ValueError("Require a positive residual evaluation budget")
    ep = reference["parent"]
    parent_tau = ep["parameters"]["log_tau_meal"]
    if not SPEC["log_tau_first"][1] <= parent_tau <= SPEC["log_tau_first"][2]:
        raise ValueError("Parent transit time outside the registered range")
    inputs = forcing(reference, rows, ep["substeps"])
    obs = np.stack(
        [[ode._vector(row, "targets", name) for name in ode.TARGETS] for row in rows]
    ).transpose(0, 2, 1)
    scales = np.asarray([ep["scales"][n] for n in ode.TARGETS])
    d = max(
        1, min(obs.shape[1] - 1, round(CHANGE_MIN / (inputs.f.dt * inputs.f.substeps)))
    )
    initial, lo, hi = np.array(list(SPEC.values())).T.copy()
    base = initial.copy()
    base[:2] = parent_tau
    nfev, best_loss, best = 0, np.inf, base

    def residual(vec):
        nonlocal nfev, best_loss, best
        if nfev >= budget:
            raise ode._Ceiling
        nfev += 1
        y = curves(reference, dict(zip(SPEC, vec, strict=True)), inputs)
        err = (y - obs) / scales
        # The increment compares changes across an interval, in units of a
        # training insulin standard deviation. Give the shape term unit weight.
        result = np.r_[err[:, 1:].ravel(), (err[:, d:, 1] - err[:, :-d, 1]).ravel()]
        loss = float(np.mean(result**2))
        if loss < best_loss:
            best_loss, best = loss, vec.copy()
        return result

    residual(base)
    try:
        opt = least_squares(
            residual,
            initial,
            bounds=(lo, hi),
            method="trf",
            max_nfev=budget,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
        )
        status = "converged" if opt.success else "evaluation_limit"
    except ode._Ceiling:
        status = "evaluation_limit"
    if not np.isfinite(best_loss):
        raise ValueError("No finite transit fit")
    return {
        "reference": reference,
        "family": "transit",
        "parameters": dict(zip(SPEC, best.tolist(), strict=True)),
        "fit_ids": keys,
        "budget": budget,
        "nfev": nfev,
        "status": status,
        "objective": best_loss,
    }


def equations() -> dict:
    """Give the fitted revisions relative to the recorded parent equations."""
    return {
        "u": "supplied meal rate divided by its fitting standard deviation",
        "history": "60 H' = u-H; w=H/(H+exp(log_half_history))",
        "routing": "tau1 F'=u(1-w)-F; tau2 S'=uw-S; R=F+S",
        "glucose": "replace parent filtered meal drive by exp(log_meal_gain)*R",
        "secretion": "tauJ J'=R-J; add early_secretion*R+late_secretion*J+"
        "glucose_modulation*J*tanh((Gp-Gstar)/sd_Gp) to standardized stimulated drive",
        "disposal": (
            "multiply parent insulin-action coefficient by "
            "exp(action_modulation*J/(1+J))"
        ),
        "initials": "H=F=S=J=0; preserve parent initial conditions for other states",
        "time_constants": (
            "tau1, tau2 and tauJ are exponentials of their fitted log time constants"
        ),
    }
