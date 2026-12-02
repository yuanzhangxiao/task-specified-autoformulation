"""Continue the routed T2 insulin fit with explicit peak and recovery tolerances."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from scripts import t2_conditional_insulin_fit as previous
from scripts import t2_meal_shape_audit as shape

MODES = ("control", "targeted")
SOURCES = previous.SOURCES
STARTS = previous.STARTS
predict = previous.predict


@dataclass(frozen=True)
class MealEvidence:
    """Measured contrasts on one fitting meal in physical time and concentration."""

    row: int
    time: np.ndarray
    start: int
    end_level: float
    late_change: float | None
    rise: float
    rise_tolerance: float
    peak_times: np.ndarray
    high: np.ndarray
    low: np.ndarray
    gap: np.ndarray

    @classmethod
    def from_row(cls, row: int, t: np.ndarray, y: np.ndarray, start: int):
        """Preserve measured troughs and shoulders separating the prominent peaks."""
        peaks, properties = find_peaks(y[start:], prominence=shape.PROMINENCE)
        peaks += start
        dominant = start + int(np.argmax(y[start:]))
        rise = float(y[dominant] - y[start])
        bounds: dict[tuple[int, int], float] = {}

        def require_gap(high: int, low: int, limit: float) -> None:
            # Never demand more contrast than occurred in the observation.
            gap = min(limit, float(y[high] - y[low]))
            if gap > 0:
                pair = (high, low)
                bounds[pair] = max(bounds.get(pair, 0.0), gap)

        for peak, left, right in zip(
            peaks,
            properties["left_bases"] + start,
            properties["right_bases"] + start,
            strict=True,
        ):
            # Each peak must rise above and fall towards its two observed bases.
            for base in (left, right):
                require_gap(peak, base, shape.PROMINENCE + 0.5)
            for delta in (-shape.TIMING_MIN, shape.TIMING_MIN):
                shoulder = start + int(np.argmin(abs(t[start:] - (t[peak] + delta))))
                require_gap(peak, shoulder, shape.ABSOLUTE_INSULIN)
            require_gap(dominant, peak, shape.ABSOLUTE_INSULIN)
        for a, b in pairwise(peaks):
            valley = a + int(np.argmin(y[a : b + 1]))
            for peak in (a, b):
                require_gap(peak, valley, shape.PROMINENCE + 0.5)
        return cls(
            row,
            t,
            start,
            float(y[-1]),
            float(y[-1] - np.interp(t[-1] - 60, t, y))
            if t[-1] - t[start] >= 60
            else None,
            rise,
            max(shape.ABSOLUTE_INSULIN, shape.RISE_FRACTION * abs(rise)),
            t[peaks],
            np.array([a for a, _ in bounds], dtype=int),
            np.array([b for _, b in bounds], dtype=int),
            np.array(list(bounds.values())),
        )

    def level_errors(self, y: np.ndarray) -> np.ndarray:
        """Signed errors in units of the published end, rise and late tolerances."""
        errors = [
            (y[-1] - self.end_level) / shape.ABSOLUTE_INSULIN,
            (max(y[self.start :]) - y[self.start] - self.rise) / self.rise_tolerance,
        ]
        if self.late_change is not None:
            change = y[-1] - np.interp(self.time[-1] - 60, self.time, y)
            errors.append((change - self.late_change) / shape.ABSOLUTE_INSULIN)
        return np.array(errors)

    def ordered_peaks(self, y: np.ndarray) -> bool:
        """Check the number and sampled times of all prominent insulin peaks."""
        predicted = self.time[
            self.start + find_peaks(y[self.start :], prominence=shape.PROMINENCE)[0]
        ]
        return len(predicted) == len(self.peak_times) and bool(
            np.all(np.abs(predicted - self.peak_times) <= shape.TIMING_MIN)
        )


def _meals(rows: list[dict], insulin: np.ndarray) -> list[MealEvidence]:
    out = []
    for i, row in enumerate(rows):
        meal = previous.model.base.ode._vector(
            row, "inputs", previous.model.base.ode.MEAL
        )
        active = np.flatnonzero(meal > 0)
        if len(active):
            out.append(
                MealEvidence.from_row(
                    i, np.asarray(row["time"]), insulin[i], max(0, active[0] - 1)
                )
            )
    return out


def _target(
    meals: list[MealEvidence], insulin: np.ndarray
) -> tuple[np.ndarray, tuple[int, int]]:
    """Count failed fitting meals and features; return continuous solver residuals."""
    blocks = []
    failures = missed_events = 0
    for ev in meals:
        y = insulin[ev.row]
        errors = ev.level_errors(y)
        missed = int(np.count_nonzero(abs(errors) > 1)) + int(not ev.ordered_peaks(y))
        failures += missed
        missed_events += int(missed > 0)
        # Leave a half-pmol/L margin for the 5-pmol/L level checks.
        blocks.extend(np.maximum(abs(errors) - 0.9, 0))
        if len(ev.gap):
            violations = np.maximum(ev.gap - (y[ev.high] - y[ev.low]), 0)
            blocks.extend(violations / (shape.ABSOLUTE_INSULIN * np.sqrt(len(ev.gap))))
    return np.asarray(blocks) / np.sqrt(max(1, len(meals))), (missed_events, failures)


def selection_key(fit: dict) -> tuple:
    """Compare starts within the same fold, glucose source and objective."""
    return tuple(fit["rank"])


def fit(
    ep: dict,
    rows: list[dict],
    signal: str,
    mode: str,
    *,
    start: str = "archived",
    budget: int = 1200,
) -> dict:
    """Continue a matched conditional fit and keep its best training iterate."""
    previous._validate(ep, signal)
    if (
        ep.get("fit_source") != signal
        or "recovery_mode" in ep
        or mode not in MODES
        or start not in STARTS
        or type(budget) is not int
        or budget < (1 if start == "archived" else 2)
    ):
        raise ValueError(
            "Require a matching archived insulin fit, mode, start and evaluation budget"
        )
    ids = [r["trajectory_id"] for r in rows]
    ref = ep["reference"]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or set(ids) != set(ep["fit_ids"])
        or set(ids) != set(ref["fit_ids"])
        or any(not i.startswith("train_") for i in ids)
    ):
        raise ValueError("Require exactly the original public fitting events")

    f, gp = previous._glucose(ep, rows, signal, ref["substeps"])
    evidence = previous.InsulinEvidence.from_fit(rows, ref)
    meals = _meals(rows, evidence.observed[..., 1])
    excited = bool(np.any(f.infusion))
    free = [k for k in previous.INSULIN_PARAMETERS if excited or k != "i_infusion"]
    spec = previous.model.base.parameter_spec("secretion")
    lo, hi = np.array([spec[k][1:] for k in free]).T
    parameters = ep["parameters"]
    start_p = previous._start(parameters, start)
    x0 = np.array([start_p[k] for k in free])
    original = np.array([parameters[k] for k in free])
    calls, best_rank, best_x = 0, None, original.copy()

    def evaluate(x):
        nonlocal calls, best_x, best_rank
        if calls >= budget:
            raise previous.model.base.ode._Ceiling
        calls += 1
        p = parameters | dict(zip(free, x, strict=True))
        insulin = previous.diagnostic.conditional_insulin(
            ep | {"parameters": p}, f, gp
        )[:, :: f.substeps]
        res = evidence.residuals(insulin)
        prefix = ()
        if mode == "targeted":
            extra, prefix = _target(meals, insulin)
            res = np.concatenate((res, extra))
        rank = (*prefix, float(res @ res))
        if not np.isfinite(rank[-1]):
            raise ValueError("Nonfinite insulin residual")
        if best_rank is None or rank < best_rank:
            best_rank, best_x = rank, x.copy()
        return res, rank

    _, archive_rank = evaluate(original)
    start_rank = archive_rank if start == "archived" else evaluate(x0)[1]
    status, termination, optimality, message = (
        "evaluation_limit",
        None,
        None,
        "Residual evaluation ceiling reached",
    )
    try:
        sol = least_squares(
            lambda x: evaluate(x)[0], x0, bounds=(lo, hi), method="trf", max_nfev=budget
        )
        status = "converged" if sol.success else "evaluation_limit"
        termination, optimality, message = (
            int(sol.status),
            float(sol.optimality),
            sol.message,
        )
    except previous.model.base.ode._Ceiling:
        pass

    return ep | {
        "parameters": parameters | dict(zip(free, best_x.tolist(), strict=True)),
        "fit_source": signal,
        "recovery_mode": mode,
        "recovery_start": start,
        "fit_ids": ids,
        "free_parameters": free,
        "start_parameters": start_p,
        "budget": budget,
        "nfev": calls,
        "source_nfev": ep["nfev"],
        "source_objective": ep["objective"],
        "archived_objective": archive_rank[-1],
        "start_objective": start_rank[-1],
        "archived_rank": list(archive_rank),
        "start_rank": list(start_rank),
        "rank": list(best_rank),
        "objective": best_rank[-1],
        "fitting_meals": len(meals),
        "status": status,
        "solver_status": termination,
        "solver_message": message,
        "solver_optimality": optimality,
    }
