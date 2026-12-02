"""Fit the same insulin equation under measured or previously simulated glucose."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from scripts import check_t2_peak_revision_glucose_input as diagnostic
from scripts import t2_meal_peak_revision as model

SOURCES = ("simulated", "measured")
STARTS = ("archived", "fast", "slow")
INSULIN_PARAMETERS = (
    "log_tau_insulin",
    "log_tau_delay",
    "i_meal",
    "i_glucose",
    "i_offset",
    "i_egp",
    "i_infusion",
)


def _validate(endpoint: dict, source: str) -> None:
    if (endpoint["family"], endpoint["mode"], endpoint["drive"]) != (
        "secretion",
        "routed",
        "combined",
    ) or source not in SOURCES:
        raise ValueError(
            "Require the routed secretion equation and a registered glucose source"
        )
    model.prior.prior._parameters(endpoint)


def _glucose(endpoint: dict, rows: list[dict], source: str, substeps: int):
    """Build native-grid forcing with future glucose only in the diagnostic."""
    ref = endpoint["reference"]
    forcing = model.base._forcing(ref, rows, substeps)
    if source == "simulated":
        # Glucose is independent of all seven fitted coordinates in this ODE.
        y = model._curves(
            "secretion",
            "routed",
            endpoint["parameters"],
            ref,
            replace(forcing, substeps=1),
        )
        return forcing, y[..., 0]
    t = np.asarray(rows[0]["time"])
    native = np.linspace(t[0], t[-1], forcing.meal.shape[1])
    return forcing, np.stack(
        [
            np.interp(native, t, model.base.ode._vector(row, "targets", "Gp"))
            for row in rows
        ]
    )


def predict(
    endpoint: dict, row: dict, source: str, *, substeps: int | None = None
) -> dict:
    """Forecast all three targets; measured mode is a conditional diagnostic."""
    _validate(endpoint, source)
    if source == "simulated":
        return model.predict(endpoint, row, substeps=substeps)
    if not row["trajectory_id"].startswith("train_"):
        raise ValueError("Measured-glucose diagnostics require a public training event")
    ref, p = endpoint["reference"], endpoint["parameters"]
    n = ref["substeps"] if substeps is None else substeps
    f, gp = _glucose(endpoint, [row], source, n)
    insulin = diagnostic.conditional_insulin(endpoint, f, gp)
    stats = ref["normalizers"]
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    action = model.base.ode._lag(
        (insulin - im) / ins, (f.i0 - im) / ins, np.exp(p["log_tau_action"]), f.dt
    )
    disposal = (
        um
        - stats["Uii"][0]
        + us
        * (
            p["d_offset"]
            + p["d_glucose"] * (gp - gm) / gs
            + p["d_tissue"] * f.gt
            + p["d_action"] * action
        )
    )
    return {
        k: v[0, ::n]
        for k, v in zip(
            model.base.ode.TARGETS,
            (gp, insulin, f.uii + np.maximum(disposal, 0)),
            strict=True,
        )
    }


@dataclass(frozen=True)
class InsulinEvidence:
    """Common insulin loss on time series, peak/trough contrasts and fasting levels."""

    observed: np.ndarray
    insulin_scale: float
    features: model.base.MealFeatures | None
    contrasts: dict
    first: model.prior.prior.FirstRise | None
    phases: model.prior.PhaseRises | None
    timing: model.TimingEvidence

    @classmethod
    def from_fit(cls, rows: list[dict], reference: dict) -> InsulinEvidence:
        y = np.asarray(
            [
                [model.base.ode._vector(row, "targets", k) for k in ("Gp", "I")]
                for row in rows
            ]
        ).transpose(0, 2, 1)
        scales = np.array([reference["scales"][k] for k in ("Gp", "I")])
        return cls(
            y,
            scales[1],
            model.base.MealFeatures.from_fit(rows, y, scales),
            model.prior.peak.contrasts(rows, y),
            model.prior.prior.FirstRise.from_fit(rows, y),
            model.prior.PhaseRises.from_fit(rows, y),
            model.TimingEvidence.from_fit(rows, y, scales),
        )

    def residuals(self, insulin: np.ndarray) -> np.ndarray:
        """Hold glucose at the same observed clock in scoring both driver choices."""
        y = self.observed.copy()
        y[..., 1] = insulin
        err = (insulin[:, 1:] - self.observed[:, 1:, 1]) / self.insulin_scale
        blocks = [err.ravel() / np.sqrt(err.size)]
        if self.features is not None:
            # Gp is fixed at the observed times in both arms here. The soft lag
            # loss and insulin peak-time loss therefore have the same time error.
            blocks.extend(self.features.residuals(y, self.insulin_scale))
        blocks.extend(model.prior.peak.order_residuals(self.contrasts, y))
        if self.first is not None:
            blocks.append(self.first.residuals(y))
        if self.phases is not None:
            blocks.append(self.phases.residuals(y))
        blocks.extend(self.timing.residuals(y))
        return np.concatenate(blocks)


def _start(parameters: dict, start: str) -> dict:
    """Use prespecified fast-dominant or slow-dominant initial coefficient vectors."""
    if start == "archived":
        return parameters.copy()
    fast = start == "fast"
    return parameters | {
        "log_tau_insulin": float(np.log(6 if fast else 35)),
        "log_tau_delay": float(np.log(18 if fast else 85)),
        "i_meal": 1.5 if fast else 0.2,
        "i_glucose": 0.2 if fast else 1.5,
        "i_offset": 0.0,
        "i_egp": -0.8,
    }


def fit(
    endpoint: dict,
    rows: list[dict],
    source: str,
    *,
    budget: int = 1200,
    start: str = "archived",
) -> dict:
    """Refit only insulin coordinates; charge all residual evaluations to one start."""
    _validate(endpoint, source)
    if (
        start not in STARTS
        or type(budget) is not int
        or budget < (1 if start == "archived" else 2)
    ):
        raise ValueError(
            "Require a registered start and enough evaluations to score it"
        )
    ids = [row["trajectory_id"] for row in rows]
    ref = endpoint["reference"]
    if (
        "fit_source" in endpoint
        or not ids
        or len(set(ids)) != len(ids)
        or set(ids) != set(endpoint["fit_ids"])
        or set(ids) != set(ref["fit_ids"])
        or any(not i.startswith("train_") for i in ids)
    ):
        raise ValueError(
            "Require the original model and exactly its public fitting events"
        )
    f, gp = _glucose(endpoint, rows, source, ref["substeps"])
    excited = bool(np.any(f.infusion))
    free = [k for k in INSULIN_PARAMETERS if excited or k != "i_infusion"]
    spec = model.base.parameter_spec("secretion")
    lo, hi = np.array([spec[k][1:] for k in free]).T
    evidence = InsulinEvidence.from_fit(rows, ref)
    p = endpoint["parameters"]
    start_p = _start(p, start)
    original = np.array([p[k] for k in free])
    x0 = np.array([start_p[k] for k in free])
    calls, best, best_x = 0, np.inf, original.copy()

    def residual(x):
        nonlocal calls, best, best_x
        if calls >= budget:
            raise model.base.ode._Ceiling
        calls += 1
        params = p | dict(zip(free, x, strict=True))
        insulin = diagnostic.conditional_insulin(
            endpoint | {"parameters": params}, f, gp
        )
        res = evidence.residuals(insulin[:, :: f.substeps])
        cost = float(res @ res)
        if cost < best:
            best, best_x = cost, x.copy()
        return res

    residual(original)
    archived_loss = best
    if start == "archived":
        start_loss = archived_loss
    else:
        r = residual(x0)
        start_loss = float(r @ r)
    termination, optimality, message = None, None, "Residual evaluation ceiling reached"
    try:
        result = least_squares(
            residual, x0, bounds=(lo, hi), max_nfev=budget, method="trf"
        )
        status = "converged" if result.success else "evaluation_limit"
        termination, optimality, message = (
            int(result.status),
            float(result.optimality),
            result.message,
        )
    except model.base.ode._Ceiling:
        status = "evaluation_limit"
    if not np.isfinite(best):
        raise ValueError("No finite insulin fit")
    return endpoint | {
        "parameters": p | dict(zip(free, best_x.tolist(), strict=True)),
        "fit_source": source,
        "fit_start": start,
        "fit_ids": ids,
        "free_parameters": free,
        "start_parameters": start_p,
        "budget": budget,
        "nfev": calls,
        "source_nfev": endpoint["nfev"],
        "source_objective": endpoint["objective"],
        "archived_objective": archived_loss,
        "start_objective": start_loss,
        "objective": best,
        "status": status,
        "solver_status": termination,
        "solver_message": message,
        "solver_optimality": optimality,
    }
