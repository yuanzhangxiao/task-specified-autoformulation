"""Compare matched continuations with measured insulin peak contrasts on fit events."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from scripts import t2_paired_peak_delay_fits as base

PROMINENCE = 10.0  # pmol/L reporting threshold for prominent insulin peaks
CONTRAST_WEIGHT = 0.15  # same unitless loss weight as a 10-minute timing error
REVERSAL_SLACK = PROMINENCE / 2


@dataclass(frozen=True)
class Contrast:
    """Training-only signed upper/lower comparisons at predetermined sampled times."""

    event: np.ndarray
    later: np.ndarray
    earlier: np.ndarray
    direction: np.ndarray
    truth: np.ndarray
    weights: np.ndarray


def _comparisons(time: np.ndarray, insulin: np.ndarray, onset: int) -> tuple:
    """Find peak/valley contrasts and order bounds along each response limb."""
    peaks = onset + find_peaks(insulin[onset:], prominence=PROMINENCE)[0]
    dominant = onset + int(np.argmax(insulin[onset:]))
    # Include a dominant endpoint, which the internal-peak count omits.
    peaks = np.unique(np.r_[peaks, dominant])
    peak_pairs: set[tuple[int, int]] = set()
    turns = {onset, len(time) - 1, *peaks.tolist()}
    for p in peaks:
        for delta in (-base.PEAK_MINUTES, base.PEAK_MINUTES):
            k = int(np.argmin(abs(time - (time[p] + delta))))
            if k >= onset and k != p:
                peak_pairs.add((p, k))
    for p, q in pairwise(peaks):
        valley = p + int(np.argmin(insulin[p : q + 1]))
        turns.add(valley)
        peak_pairs.update((peak, valley) for peak in (p, q) if peak != valley)
    runners = [p for p in peaks if p != dominant]
    if runners:
        peak_pairs.add((dominant, max(runners, key=lambda p: insulin[p])))

    # On an observed rising limb, penalize a forecast fall more than half a
    # prominence beyond any observed fall (vice versa on descending limbs).
    # Include all pairs on the ten-minute grid to catch broad spurious peaks.
    order = sorted(turns)
    limb_pairs = []
    for start, end in pairwise(order):
        sign = float(np.sign(insulin[end] - insulin[start]))
        if not sign:
            continue
        grid = np.arange(time[start], time[end], base.PEAK_MINUTES)
        ids = np.unique(np.r_[np.searchsorted(time, grid), end])
        prev, later = np.triu_indices(len(ids), k=1)
        limb_pairs.extend(
            zip(ids[later], ids[prev], np.full(len(prev), sign), strict=True)
        )
    return sorted(peak_pairs), limb_pairs


def contrasts(rows: list[dict], observed: np.ndarray) -> dict[str, Contrast]:
    """Freeze observations, time pairs, and equal per-event weights in each group."""
    groups = {"peak_height": [], "limb_order": []}
    for event, row in enumerate(rows):
        active = np.flatnonzero(base.ode._vector(row, "inputs", base.ode.MEAL) > 0)
        if not len(active):
            continue
        insulin = observed[event, :, 1]
        peak, limbs = _comparisons(
            np.asarray(row["time"], dtype=float), insulin, max(0, active[0] - 1)
        )
        for group, pairs in (
            ("peak_height", [(a, b, 1) for a, b in peak]),
            ("limb_order", limbs),
        ):
            if pairs:
                groups[group].append((event, pairs))
    out = {}
    for group, items in groups.items():
        if not items:
            continue
        index, end, start, sign, weights = [], [], [], [], []
        for event, pairs in items:
            i, j, s = zip(*pairs, strict=True)
            index.extend([event] * len(i))
            end.extend(i)
            start.extend(j)
            sign.extend(s)
            weights.extend([1.0 / np.sqrt(len(items) * len(i))] * len(i))
        truth = observed[index, end, 1] - observed[index, start, 1]
        out[group] = Contrast(
            np.asarray(index),
            np.asarray(end),
            np.asarray(start),
            np.asarray(sign),
            truth,
            np.asarray(weights),
        )
    return out


def order_residuals(groups: dict[str, Contrast], forecast: np.ndarray) -> list:
    """Match local peak contrasts and penalize excess within-limb reversals."""
    blocks = []
    for name, g in groups.items():
        delta = forecast[g.event, g.later, 1] - forecast[g.event, g.earlier, 1]
        if name == "peak_height":
            errors = delta - g.truth
        else:
            permitted = np.maximum(-g.direction * g.truth, 0.0) + REVERSAL_SLACK
            errors = np.maximum(-g.direction * delta - permitted, 0.0)
        blocks.append((CONTRAST_WEIGHT / PROMINENCE) * g.weights * errors)
    return blocks


def fit(
    endpoint: dict, rows: list[dict], *, budget: int = 600, use_peak_order: bool = True
) -> dict:
    """Continue a primary fit with the original or peak-order objective."""
    family, ref = endpoint["family"], endpoint["reference"]
    spec = base.parameter_spec(family)
    ids = [r["trajectory_id"] for r in rows]
    if (
        not ids
        or len(ids) != len(set(ids))
        or set(ids) != set(endpoint["fit_ids"])
        or set(ids) != set(ref["fit_ids"])
        or any(not k.startswith("train_") for k in ids)
        or "primary_nfev" in endpoint
    ):
        raise ValueError(
            "Require a primary endpoint with the identical training cohort"
        )
    if type(use_peak_order) is not bool or type(budget) is not int or budget < 1:
        raise ValueError("Require a Boolean choice and positive continuation budget")
    if set(endpoint["parameters"]) != set(spec):
        raise ValueError("Invalid primary parameters")
    x0 = np.asarray([endpoint["parameters"][k] for k in spec], dtype=float)
    _, lo, hi = np.array(list(spec.values())).T
    if not np.isfinite(x0).all() or np.any(x0 < lo) or np.any(x0 > hi):
        raise ValueError("Invalid primary parameters")
    forcing = base._forcing(ref, rows, ref["substeps"])
    obs = np.array(
        [
            [base.ode._vector(r, "targets", name) for name in base.ode.TARGETS]
            for r in rows
        ]
    ).transpose(0, 2, 1)
    scales = np.array([ref["scales"][k] for k in base.ode.TARGETS])
    features = base.MealFeatures.from_fit(rows, obs, scales)
    groups = contrasts(rows, obs) if use_peak_order else {}
    calls, best, best_x = 0, np.inf, x0.copy()

    def residual(x):
        nonlocal calls, best, best_x
        if calls >= budget:
            raise base.ode._Ceiling
        calls += 1
        y = base._curves(family, dict(zip(spec, x, strict=True)), ref, forcing)
        err = ((y[:, 1:] - obs[:, 1:]) / scales).ravel()
        blocks = [err / np.sqrt(err.size)]
        if features is not None:
            blocks.extend(features.residuals(y, scales[1]))
        blocks.extend(order_residuals(groups, y))
        out = np.concatenate(blocks)
        value = float(out @ out)
        if value < best:
            best, best_x = value, x.copy()
        return out

    residual(x0)
    start_loss = best
    try:
        res = least_squares(
            residual, x0, bounds=(lo, hi), method="trf", max_nfev=budget
        )
        status = "converged" if res.success else "evaluation_limit"
    except base.ode._Ceiling:
        status = "evaluation_limit"
    if not np.isfinite(best):
        raise ValueError("No finite continuation")
    return endpoint | {
        "parameters": dict(zip(spec, best_x.tolist(), strict=True)),
        "nfev": calls,
        "budget": budget,
        "objective": best,
        "status": status,
        "primary_nfev": endpoint["nfev"],
        "primary_budget": endpoint["budget"],
        "primary_objective": endpoint["objective"],
        "start_objective": start_loss,
        "use_peak_order": use_peak_order,
        "contrast_counts": {k: len(v.truth) for k, v in groups.items()},
    }
