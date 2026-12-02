"""Fit nested saturating drives in the five-state routed secretion equation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from scripts import t2_conditional_insulin_fit as previous
from scripts import t2_peak_recovery_fit as recovery

ARMS = ("linear", "saturate_meal", "saturate_glucose")
SOURCES = previous.SOURCES
STARTS = previous.STARTS
# The driver is scaled with fitting-event normalizers in either nonlinear arm.
B_MAX = 16.0
ode = previous.model.base.ode


def _shape(arm: str, curvature: float) -> None:
    if (
        arm not in ARMS
        or not np.isfinite(curvature)
        or not 0 <= curvature <= B_MAX
        or (arm == "linear" and curvature != 0)
    ):
        raise ValueError("Require a registered drive with valid curvature")


def saturate(x: np.ndarray, curvature: float) -> np.ndarray:
    """Apply a concave response to nonnegative, scaled driver values."""
    if np.any(x < 0) or not np.isfinite(x).all():
        raise ValueError("Saturation requires a finite nonnegative driver")
    return x / (1.0 + curvature * x)


@dataclass(frozen=True)
class Drives:
    """Forcing components shared by all insulin iterates in a fitting fold."""

    meal: np.ndarray
    excess: np.ndarray
    normalized_initial: np.ndarray
    basal: np.ndarray

    @classmethod
    def prepare(cls, ep: dict, f: ode._Forcing, gp: np.ndarray) -> Drives:
        if (
            gp.shape != f.meal.shape
            or np.any(gp < 0)
            or not np.isfinite(gp).all()
            or not np.allclose(gp[:, 0], f.g0, rtol=1e-12, atol=1e-10)
            or np.any(f.meal < 0)
        ):
            raise ValueError("Require nonnegative meal and glucose with known initials")
        ref = ep["reference"]
        gm, gs = ref["normalizers"]["Gp"]
        threshold = np.maximum(f.g0, ref["fasting_glucose"])[:, None]
        return cls(
            ode._lag(
                f.meal,
                np.zeros_like(f.i0),
                np.exp(ep["parameters"]["log_tau_meal"]),
                f.dt,
            ),
            np.maximum(0, (gp - threshold) / gs),
            (gp[:, :1] - gm) / gs,
            ref["basal_level"]
            * np.exp(-np.maximum((ref["fasting_glucose"] - gp) / gs, 0)),
        )

    def insulin(
        self, ep: dict, f: ode._Forcing, arm: str, curvature: float
    ) -> np.ndarray:
        """Both basal and stimulated insulin paths receive the same revised drive."""
        ref, p = ep["reference"], ep["parameters"]
        im, scale = ref["normalizers"]["I"]
        meal = saturate(self.meal, curvature) if arm == "saturate_meal" else self.meal
        excess = (
            saturate(self.excess, curvature)
            if arm == "saturate_glucose"
            else self.excess
        )
        direct = p["i_meal"] * meal
        delayed = ode._lag(
            p["i_glucose"] * excess,
            np.zeros_like(f.i0),
            np.exp(p["log_tau_delay"]),
            f.dt,
        )
        stimulus = direct + p["i_glucose"] * self.normalized_initial + delayed
        h = im + scale * (
            p["i_offset"] + p["i_egp"] * f.egp + p["i_infusion"] * f.infusion + stimulus
        )
        return ode._lag(
            np.maximum(self.basal + scale * (direct + delayed), h),
            f.i0,
            np.exp(p["log_tau_insulin"]),
            f.dt,
        )


def conditional_insulin(ep: dict, forcing: ode._Forcing, gp: np.ndarray) -> np.ndarray:
    """Replay all native insulin time steps for measured or simulated glucose."""
    arm, b = ep["shape_arm"], ep["curvature"]
    _shape(arm, b)
    previous._validate(ep, "simulated")
    return Drives.prepare(ep, forcing, gp).insulin(ep, forcing, arm, b)


def predict(ep: dict, row: dict, signal: str, *, substeps: int | None = None) -> dict:
    """Forecast with simulated glucose, or diagnose using a training glucose curve."""
    previous._validate(ep, signal)
    arm, b = ep["shape_arm"], ep["curvature"]
    _shape(arm, b)
    if signal == "measured" and not row["trajectory_id"].startswith("train_"):
        raise ValueError("Measured-glucose diagnostics require a public training event")
    ref, p = ep["reference"], ep["parameters"]
    n = ref["substeps"] if substeps is None else substeps
    f, gp = previous._glucose(ep, [row], signal, n)
    insulin = Drives.prepare(ep, f, gp).insulin(ep, f, arm, b)
    stats = ref["normalizers"]
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    action = ode._lag(
        (insulin - im) / ins, (f.i0 - im) / ins, np.exp(p["log_tau_action"]), f.dt
    )
    d = (
        um
        - stats["Uii"][0]
        + us
        * (
            p["d_offset"]
            + p["d_glucose"] * ((gp - gm) / gs)
            + p["d_tissue"] * f.gt
            + p["d_action"] * action
        )
    )
    out = dict(
        zip(
            ode.TARGETS,
            (gp[0, ::n], insulin[0, ::n], (f.uii + np.maximum(0, d))[0, ::n]),
            strict=True,
        )
    )
    if any(np.any(y < -1e-10) or not np.isfinite(y).all() for y in out.values()):
        raise ValueError("Nonfinite or negative forecast")
    return out


def fit(
    ep: dict, rows: list[dict], arm: str, *, start: str = "archived", budget: int = 1200
) -> dict:
    """Minimize the archived insulin objective with a shared residual-call ceiling."""
    previous._validate(ep, "simulated")
    if (
        arm not in ARMS
        or start not in STARTS
        or type(budget) is not int
        or budget < (1 if start == "archived" else 2)
        or ep.get("fit_source") != "simulated"
        or "shape_arm" in ep
        or "recovery_mode" in ep
    ):
        raise ValueError(
            "Require a simulated-glucose parent, registered arm/start and valid budget"
        )
    if arm == "linear":
        fit = recovery.fit(ep, rows, "simulated", "control", start=start, budget=budget)
        return fit | {
            "shape_arm": arm,
            "curvature": 0.0,
            "shape_start": start,
            "start_curvature": 0.0,
        }
    ids = [r["trajectory_id"] for r in rows]
    ref = ep["reference"]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or set(ids) != set(ep["fit_ids"])
        or set(ids) != set(ref["fit_ids"])
        or not all(i.startswith("train_") for i in ids)
    ):
        raise ValueError("Require exactly the original public fitting events")
    f, gp = previous._glucose(ep, rows, "simulated", ref["substeps"])
    drives = Drives.prepare(ep, f, gp)
    evidence = previous.InsulinEvidence.from_fit(rows, ref)
    free = [
        k
        for k in previous.INSULIN_PARAMETERS
        if k != "i_infusion" or np.any(f.infusion)
    ]
    spec = previous.model.base.parameter_spec("secretion")
    params = ep["parameters"]
    start_p = previous._start(params, start)
    # Every nonlinear start is exactly nested at its corresponding linear start.
    x0 = np.array([*[start_p[k] for k in free], 0.0])
    lower, upper = np.array([*(spec[k][1:] for k in free), (0, B_MAX)]).T
    original = np.array([*[params[k] for k in free], 0.0])
    best, calls, best_x = np.inf, 0, original.copy()

    def residual(x):
        nonlocal best, calls, best_x
        if calls >= budget:
            raise ode._Ceiling
        calls += 1
        point = params | dict(zip(free, x[:-1], strict=True))
        insulin = drives.insulin(ep | {"parameters": point}, f, arm, x[-1])
        res = evidence.residuals(insulin[:, :: f.substeps])
        cost = float(res @ res)
        if not np.isfinite(cost):
            raise ValueError("Nonfinite insulin fitting loss")
        if cost < best:
            best, best_x = cost, x.copy()
        return res

    residual(original)
    archived_loss = best
    start_loss = best
    if start != "archived":
        r = residual(x0)
        start_loss = float(r @ r)
    status, termination, optimality, message = (
        "evaluation_limit",
        None,
        None,
        "Residual evaluation ceiling reached",
    )
    try:
        sol = least_squares(
            residual, x0, bounds=(lower, upper), method="trf", max_nfev=budget
        )
        status = "converged" if sol.success else "evaluation_limit"
        termination, optimality, message = (
            int(sol.status),
            float(sol.optimality),
            sol.message,
        )
    except ode._Ceiling:
        pass
    return ep | {
        "parameters": params | dict(zip(free, best_x[:-1].tolist(), strict=True)),
        "shape_arm": arm,
        "curvature": float(best_x[-1]),
        "shape_start": start,
        "fit_ids": ids,
        "start_curvature": 0.0,
        "start_parameters": start_p,
        "free_parameters": [*free, "curvature"],
        "objective": best,
        "nfev": calls,
        "budget": budget,
        "source_objective": ep["objective"],
        "source_nfev": ep["nfev"],
        "archived_objective": archived_loss,
        "start_objective": start_loss,
        "status": status,
        "solver_status": termination,
        "solver_optimality": optimality,
        "solver_message": message,
    }
