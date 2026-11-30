"""Causal whole-trajectory fits for a bounded T2 meal-response family grammar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

from autoformalism.research.preproposal_cases import T2
from scripts.matched_equation_experiment import TRAIN_FILE, _registered
from scripts.trajectory_functions import TRAIN

TARGETS = ("Gp", "I", "U")
FAMILIES = ("parent", "delay", "delay2", "recovery", "saturation")
MEAL = "meal_rate_g_per_min"
INFUSION = "insulin_pmol_per_kg_min"
# Each time constant is a log time in minutes. Other coefficients operate on
# standardized drives; external rates have zero origin to preserve fasting.
PARAMETERS = {
    "log_tau_meal": (np.log(35), np.log(2), np.log(160)),
    "log_tau_glucose": (np.log(25), np.log(2), np.log(180)),
    "log_tau_insulin": (np.log(35), np.log(2), np.log(180)),
    "log_tau_action": (np.log(40), np.log(2), np.log(240)),
    "g_offset": (0.0, -8.0, 8.0),
    "g_tissue": (0.8, -10.0, 10.0),
    "g_egp": (0.0, -10.0, 10.0),
    "g_meal": (0.5, 0.0, 40.0),
    "i_offset": (0.0, -8.0, 8.0),
    "i_egp": (-0.8, -10.0, 10.0),
    "i_meal": (0.6, 0.0, 60.0),
    "i_infusion": (0.8, 0.0, 60.0),
    "d_offset": (0.0, -8.0, 8.0),
    "d_glucose": (0.2, -12.0, 12.0),
    "d_tissue": (0.2, -12.0, 12.0),
    "d_action": (0.5, 0.0, 20.0),
}
EXTRA = {
    "recovery": ("i_glucose", (0.5, 0.0, 20.0)),
    "saturation": ("log_meal_half", (np.log(4), np.log(0.05), np.log(200))),
}


def load_rows() -> dict[str, dict]:
    """Read the pinned public training payload and return its T2 events by ID."""
    rows = _registered(TRAIN_FILE, TRAIN)["train"][T2]
    result = {r["trajectory_id"]: r for r in rows}
    if len(result) != len(rows) or any(not key.startswith("train_") for key in result):
        raise ValueError("Require unique public training events")
    return result


def parameter_spec(family: str) -> dict:
    """Return the starting vector and box for one registered equation family."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown meal response family {family!r}")
    spec = dict(PARAMETERS)
    if family in EXTRA:
        name, bounds = EXTRA[family]
        spec[name] = bounds
    return spec


def _vector(row: dict, group: str, name: str) -> np.ndarray:
    values = np.asarray(row[group][name], dtype=float)
    if values.shape != (len(row["time"]),) or not np.all(np.isfinite(values)):
        raise ValueError(f"Incomplete or nonfinite {name} trajectory")
    return values


def _normalizers(rows: list[dict]) -> dict:
    """Estimate shared feature and response scaling on fitting events only."""
    result = {}
    for group, names in (
        ("targets", TARGETS),
        ("auxiliaries", ("Gt", "EGP", "Uii")),
        ("inputs", (MEAL, INFUSION)),
    ):
        for name in names:
            values = np.concatenate([_vector(r, group, name) for r in rows])
            result[name] = [float(np.mean(values)), float(np.std(values))]
    # Constant channels still have a well-defined model for nonzero interventions.
    for name, (_, sd) in result.items():
        if sd < 1e-8:
            result[name][1] = 1.0
    return result


@dataclass(frozen=True)
class _Forcing:
    gt: np.ndarray
    egp: np.ndarray
    meal: np.ndarray
    infusion: np.ndarray
    uii: np.ndarray
    g0: np.ndarray
    i0: np.ndarray
    dt: float
    substeps: int


def _forcing(rows: list[dict], stats: dict, substeps: int) -> _Forcing:
    if not rows or type(substeps) is not int or substeps < 1:
        raise ValueError("Require event rows and a positive substep count")
    times = np.asarray(rows[0]["time"], dtype=float)
    if len(times) < 2 or not np.all(np.isfinite(times)):
        raise ValueError("Require two or more finite sample times")
    deltas = np.diff(times)
    if deltas[0] <= 0 or not np.allclose(deltas, deltas[0], rtol=1e-12, atol=1e-12):
        raise ValueError("This T2 solver requires equally spaced recorded times")
    dense = np.linspace(times[0], times[-1], (len(times) - 1) * substeps + 1)
    if any(not np.array_equal(r["time"], times) for r in rows):
        raise ValueError("Batched T2 solver requires a common time grid")

    def supplied(group: str, name: str, centered: bool) -> np.ndarray:
        values = np.stack(
            [np.interp(dense, times, _vector(r, group, name)) for r in rows]
        )
        if name == "Uii":
            if np.any(values < 0):
                raise ValueError("Uii must be nonnegative for the nonnegative balance")
            return values
        mean, scale = stats[name]
        return (values - (mean if centered else 0.0)) / scale

    initials = [
        np.asarray([r["targets"][name][0] for r in rows], dtype=float)
        for name in ("Gp", "I")
    ]
    if any(not np.all(np.isfinite(v)) or np.any(v < 0) for v in initials):
        raise ValueError(
            "Plasma glucose and insulin require finite nonnegative initials"
        )
    return _Forcing(
        supplied("auxiliaries", "Gt", True),
        supplied("auxiliaries", "EGP", True),
        supplied("inputs", MEAL, False),
        supplied("inputs", INFUSION, False),
        supplied("auxiliaries", "Uii", False),
        *initials,
        deltas[0] / substeps,
        substeps,
    )


def _lag(drive: np.ndarray, initial: np.ndarray, tau: float, dt: float) -> np.ndarray:
    """Solve tau*y' = drive-y exactly for a drive linear between adjacent knots."""
    step = dt / tau
    a = np.exp(-step)
    q = -np.expm1(-step) / step
    # y[n] = a*y[n-1] + (q-a)*drive[n-1] + (1-q)*drive[n].
    values, _ = lfilter(
        [1 - q, q - a],
        [1.0, -a],
        drive,
        axis=1,
        zi=(initial - (1 - q) * drive[:, 0])[:, None],
    )
    return values


def _curves(family: str, p: dict, stats: dict, f: _Forcing) -> np.ndarray:
    meal = _lag(f.meal, np.zeros_like(f.g0), np.exp(p["log_tau_meal"]), f.dt)
    gmean, gscale = stats["Gp"]
    imean, iscale = stats["I"]
    umean, uscale = stats["U"]
    g_drive = gmean + gscale * (
        p["g_offset"] + p["g_tissue"] * f.gt + p["g_egp"] * f.egp + p["g_meal"] * meal
    )
    gp = _lag(np.maximum(g_drive, 0.0), f.g0, np.exp(p["log_tau_glucose"]), f.dt)
    standardized_g = (gp - gmean) / gscale
    meal_i = f.meal
    if family == "delay":
        meal_i = meal
    elif family == "delay2":
        meal_i = _lag(meal, np.zeros_like(f.g0), np.exp(p["log_tau_meal"]), f.dt)
    elif family == "saturation":
        meal_i = f.meal / (1 + f.meal / np.exp(p["log_meal_half"]))
    i_drive = imean + iscale * (
        p["i_offset"]
        + p["i_egp"] * f.egp
        + p["i_meal"] * meal_i
        + p["i_infusion"] * f.infusion
        + p.get("i_glucose", 0.0) * standardized_g
    )
    insulin = _lag(np.maximum(i_drive, 0.0), f.i0, np.exp(p["log_tau_insulin"]), f.dt)
    action = _lag(
        (insulin - imean) / iscale,
        (f.i0 - imean) / iscale,
        np.exp(p["log_tau_action"]),
        f.dt,
    )
    disposal = (
        umean
        - stats["Uii"][0]
        + uscale
        * (
            p["d_offset"]
            + p["d_glucose"] * standardized_g
            + p["d_tissue"] * f.gt
            + p["d_action"] * action
        )
    )
    return np.stack((gp, insulin, f.uii + np.maximum(disposal, 0.0)), axis=-1)[
        :, :: f.substeps, :
    ]


def predict(
    endpoint: dict, row: dict, *, substeps: int | None = None
) -> dict[str, np.ndarray]:
    """Generate all targets using known forcings and observed Gp,I at t0 only."""
    family, p, stats = (
        endpoint["family"],
        endpoint["parameters"],
        endpoint["normalizers"],
    )
    if set(p) != set(parameter_spec(family)):
        raise ValueError("Parameters do not match declared equation family")
    f = _forcing([row], stats, endpoint["substeps"] if substeps is None else substeps)
    values = _curves(family, p, stats, f)[0]
    return dict(zip(TARGETS, values.T, strict=True))


class _Ceiling(Exception):
    """Actual residual-vector allowance exhausted, including finite differences."""


def fit(
    rows: list[dict], family: str, start: int, budget: int, *, substeps: int = 2
) -> dict:
    """Fit whole events and retain the best feasible residual evaluation."""
    if type(start) is not int or start < 0 or type(budget) is not int or budget < 1:
        raise ValueError("Require a nonnegative start index and positive fit budget")
    if not rows or any(not r["trajectory_id"].startswith("train_") for r in rows):
        raise ValueError("Fitting accepts only public training events")
    stats = _normalizers(rows)
    f = _forcing(rows, stats, substeps)
    scales = np.array([stats[name][1] for name in TARGETS])
    actual = np.array(
        [[_vector(r, "targets", name) for name in TARGETS] for r in rows]
    ).transpose(0, 2, 1)
    spec = parameter_spec(family)
    x0, lo, hi = np.asarray(list(spec.values())).T
    if start:
        rng = np.random.default_rng(start)
        x0 = np.clip(x0 + rng.normal(0.0, 0.55, len(x0)), lo + 1e-6, hi - 1e-6)
    best = (np.inf, None)
    neval = 0

    def residual(x: np.ndarray) -> np.ndarray:
        nonlocal best, neval
        if neval >= budget:
            raise _Ceiling
        neval += 1
        predicted = _curves(family, dict(zip(spec, x, strict=True)), stats, f)
        values = ((predicted[:, 1:] - actual[:, 1:]) / scales).ravel()
        loss = float(np.mean(values**2))
        if np.isfinite(loss) and np.min(predicted) >= -1e-10 and loss < best[0]:
            best = (loss, np.copy(x))
        return values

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
    except _Ceiling:
        status = "evaluation_limit"
    if best[1] is None:
        raise RuntimeError("No finite qualified numerical iterate within the allowance")
    return {
        "family": family,
        "parameters": dict(zip(spec, map(float, best[1]), strict=True)),
        "normalizers": stats,
        "scales": dict(zip(TARGETS, scales.tolist(), strict=True)),
        "substeps": substeps,
        "qualified": True,
        "nfev": neval,
        "start": start,
        "budget": budget,
        "status": status,
        "training_nmse": best[0],
        "fit_ids": [r["trajectory_id"] for r in rows],
    }
