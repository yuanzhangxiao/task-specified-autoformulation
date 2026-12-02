"""Matched five-state continuations for glucose-insulin timing and split meals."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from scripts import t2_sustained_glucose_drive as prior

base = prior.base
MODES = ("control", "timing", "fasting", "routed")
FAMILIES = prior.FAMILIES


def equations(family: str, mode: str) -> dict:
    """Export all equations, including the signal entering each delay."""
    if family not in FAMILIES or mode not in MODES:
        raise ValueError("Unknown timing model")
    eq = prior.equations(family, "combined")
    if mode in ("fasting", "routed"):
        eq["glucose_stimulation"] = "K=sdI*i_glucose*[(Gp-max(Gp(0),Gfast))/sdG]_+"
    if mode == "routed" and family == "absorption":
        eq["glucose"] = eq["glucose"].replace("g_meal*A", "g_meal*M")
    if mode == "routed" and family == "secretion":
        eq["extra_state"] = (
            "tau_delay*S'=i_glucose*[(Gp-max(Gp(0),Gfast))/sdG]_+-S; S(0)=0"
        )
        eq["stimulated"] = (
            "H=muI+sdI*(i_offset+i_egp*E+i_infusion*v+i_meal*M+i_glucose*z(0)+S)"
        )
        eq["glucose_stimulation"] = "K=sdI*S"
    return eq


def _curves(family: str, mode: str, p: dict, ref: dict, f: base.ode._Forcing):
    if mode in ("control", "timing"):
        return prior._curves(family, "combined", p, ref, f)
    stats = ref["normalizers"]
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    lag = base.ode._lag
    zero = np.zeros_like(f.g0)
    meal = lag(f.meal, zero, np.exp(p["log_tau_meal"]), f.dt)
    appearance = meal
    if family == "absorption":
        appearance = lag(meal, zero, np.exp(p["log_tau_delay"]), f.dt)
    glucose_input = meal if mode == "routed" else appearance
    g_drive = gm + gs * (
        p["g_offset"]
        + p["g_egp"] * f.egp
        + p["g_tissue"] * f.gt
        + p["g_meal"] * glucose_input
    )
    gp = lag(np.maximum(0, g_drive), f.g0, np.exp(p["log_tau_glucose"]), f.dt)
    z = (gp - gm) / gs
    threshold = np.maximum(f.g0, ref["fasting_glucose"])[:, None]
    k = p["i_glucose"] * np.maximum((gp - threshold) / gs, 0)
    j = p["i_meal"] * appearance
    stimulus = j + p["i_glucose"] * z
    if family == "secretion":
        tau = np.exp(p["log_tau_delay"])
        if mode == "routed":
            k = lag(k, zero, tau, f.dt)
            stimulus = j + p["i_glucose"] * z[:, :1] + k
        else:
            stimulus = lag(stimulus, p["i_glucose"] * z[:, 0], tau, f.dt)
    h = im + ins * (
        p["i_offset"] + p["i_egp"] * f.egp + p["i_infusion"] * f.infusion + stimulus
    )
    basal = ref["basal_level"] * np.exp(
        -np.maximum((ref["fasting_glucose"] - gp) / gs, 0)
    )
    insulin = lag(
        np.maximum(basal + ins * (j + k), h), f.i0, np.exp(p["log_tau_insulin"]), f.dt
    )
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
    """Roll forward from known inputs and the two observed initial targets."""
    family, mode, ref = endpoint["family"], endpoint["mode"], endpoint["reference"]
    if family not in FAMILIES or mode not in MODES or endpoint["drive"] != "combined":
        raise ValueError("Invalid timing forecast model")
    prior.prior._parameters(endpoint)
    n = ref["substeps"] if substeps is None else substeps
    y = _curves(
        family, mode, endpoint["parameters"], ref, base._forcing(ref, [row], n)
    )[0]
    if not np.isfinite(y).all() or np.min(y) < -1e-10:
        raise ValueError("Invalid timing trajectory")
    return dict(zip(base.ode.TARGETS, y.T, strict=True))


def _landmarks(t: np.ndarray, y: np.ndarray, onset: int, prominence: float) -> list:
    """Find observed peak-shoulder and peak-intervening-valley comparisons."""
    peaks = find_peaks(y[onset:], prominence=prominence)[0] + onset
    pairs = set()
    turns = list(peaks)
    for left, right in pairwise(peaks):
        valley = int(left + np.argmin(y[left : right + 1]))
        turns.append(valley)
        pairs.update(((left, valley), (right, valley)))
    for center in turns:
        for width in (-base.PEAK_MINUTES, base.PEAK_MINUTES):
            time = t[center] + width
            if t[onset] <= time <= t[-1]:
                other = int(np.argmin(abs(t - time)))
                if other != center:
                    pairs.add((center, other))
    return sorted(pairs)


@dataclass(frozen=True)
class TimingEvidence:
    """Fixed fitting observations used by the added residuals in all revision arms."""

    indices: tuple
    deltas: np.ndarray
    weights: np.ndarray
    fasting: np.ndarray
    last: np.ndarray
    resting_values: np.ndarray
    resting_scales: np.ndarray

    @classmethod
    def from_fit(cls, rows: list[dict], y: np.ndarray, scales: np.ndarray):
        t = np.asarray(rows[0]["time"])
        blocks, resting = [], []
        for e, row in enumerate(rows):
            active = np.flatnonzero(np.asarray(row["inputs"][base.ode.MEAL]) > 0)
            if not len(active):
                if not np.any(row["inputs"][base.ode.INFUSION]):
                    resting.append(e)
                continue
            onset = max(0, int(active[0]) - 1)
            for ch, prominence in enumerate((0.1 * scales[0], prior.peak.PROMINENCE)):
                pairs = _landmarks(t, y[e, :, ch], onset, prominence)
                if pairs:
                    a, b = np.asarray(pairs, dtype=int).T
                    delta = y[e, a, ch] - y[e, b, ch]
                    # Retain gradients for broad peaks and missing valleys alike.
                    # The scale gives a finite tolerance for a very shallow shoulder.
                    tol = np.maximum(0.025 * scales[ch], 0.10 * abs(delta))
                    weights = base.TIMING_WEIGHT / (tol * np.sqrt(len(a)))
                    blocks.append(
                        (np.full_like(a, e), a, b, np.full_like(a, ch), delta, weights)
                    )
        if blocks:
            e, a, b, ch, delta, weights = map(np.concatenate, zip(*blocks, strict=True))
            weights /= np.sqrt(len(blocks))
        else:
            e = a = b = ch = np.array([], dtype=int)
            delta = weights = np.empty(0)
        resting = np.asarray(resting, dtype=int)
        last = np.flatnonzero((t >= t[-1] - 60) & (t > t[0]))
        return cls(
            (e, a, b, ch),
            delta,
            weights,
            resting,
            last,
            y[resting[:, None], last, :2],
            np.array([0.1 * scales[0], prior.scores.FASTING_RMSE_LIMIT]),
        )

    def residuals(self, y: np.ndarray) -> tuple:
        e, a, b, ch = self.indices
        delta = y[e, a, ch] - y[e, b, ch]
        rest = (
            y[self.fasting[:, None], self.last, :2] - self.resting_values
        ) / self.resting_scales
        return (
            self.weights * (delta - self.deltas),
            base.TIMING_WEIGHT * rest.ravel() / np.sqrt(max(rest.size, 1)),
        )


def fit(endpoint: dict, rows: list[dict], mode: str, *, budget: int = 1200) -> dict:
    """Continue a matched meal-plus-glucose endpoint on its original fitting events."""
    family, ref = endpoint["family"], endpoint["reference"]
    if (
        family not in FAMILIES
        or mode not in MODES
        or endpoint.get("drive") != "combined"
    ):
        raise ValueError("Require a supported meal-plus-glucose endpoint")
    ids = [r["trajectory_id"] for r in rows]
    if (
        not ids
        or len(ids) != len(set(ids))
        or set(ids) != set(endpoint["fit_ids"])
        or set(ids) != set(ref["fit_ids"])
        or any(not k.startswith("train_") for k in ids)
        or "mode" in endpoint
    ):
        raise ValueError("Require an unrevised model and its identical training cohort")
    if type(budget) is not int or budget < 1:
        raise ValueError("Require a positive residual evaluation budget")
    spec, start = prior.prior._parameters(endpoint)
    _, lo, hi = np.asarray(list(spec.values())).T
    forcing = base._forcing(ref, rows, ref["substeps"])
    excited = bool(np.any(forcing.infusion))
    free = np.array([excited or k != "i_infusion" for k in spec])
    y = np.array(
        [[base.ode._vector(r, "targets", k) for k in base.ode.TARGETS] for r in rows]
    ).transpose(0, 2, 1)
    scales = np.array([ref["scales"][k] for k in base.ode.TARGETS])
    features = base.MealFeatures.from_fit(rows, y, scales)
    contrasts = prior.peak.contrasts(rows, y)
    rise = prior.prior.FirstRise.from_fit(rows, y)
    profile = prior.PhaseRises.from_fit(rows, y)
    timing = TimingEvidence.from_fit(rows, y, scales) if mode != "control" else None
    best, best_x, calls = np.inf, start.copy(), 0

    def residual(free_x):
        nonlocal best, best_x, calls
        if calls >= budget:
            raise base.ode._Ceiling
        calls += 1
        x = start.copy()
        x[free] = free_x
        curves = _curves(family, mode, dict(zip(spec, x, strict=True)), ref, forcing)
        err = ((curves[:, 1:] - y[:, 1:]) / scales).ravel()
        blocks = [err / np.sqrt(err.size)]
        if features is not None:
            blocks.extend(features.residuals(curves, scales[1]))
        blocks.extend(prior.peak.order_residuals(contrasts, curves))
        if rise is not None:
            blocks.append(rise.residuals(curves))
        if profile is not None:
            blocks.append(profile.residuals(curves))
        if timing is not None:
            blocks.extend(timing.residuals(curves))
        out = np.concatenate(blocks)
        loss = float(out @ out)
        if loss < best:
            best, best_x = loss, x
        return out

    residual(start[free])
    initial_loss = best
    try:
        res = least_squares(
            residual, start[free], bounds=(lo[free], hi[free]), max_nfev=budget
        )
        status = "converged" if res.success else "evaluation_limit"
    except base.ode._Ceiling:
        status = "evaluation_limit"
    if not np.isfinite(best):
        raise ValueError("Nonfinite timing fit")
    return endpoint | {
        "mode": mode,
        "parameters": dict(zip(spec, best_x.tolist(), strict=True)),
        "fit_ids": ids,
        "budget": budget,
        "nfev": calls,
        "status": status,
        "objective": best,
        "start_objective": initial_loss,
        "source_nfev": endpoint["nfev"],
        "source_objective": endpoint["objective"],
        "infusion_excited": excited,
        "fixed_parameters": {}
        if excited
        else {"i_infusion": endpoint["parameters"]["i_infusion"]},
        "timing_contrasts": len(timing.deltas) if timing is not None else 0,
        "resting_fit_events": len(timing.fasting) if timing is not None else 0,
    }
